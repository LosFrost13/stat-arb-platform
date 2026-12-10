"""Walk-forward multi-spread trading-desk simulator.

Monthly review (every 21 trading days), using data up to the review date:
    universe filters -> pair/basket selection -> per-variant spread paths ->
    entry thresholds fitted on the formation window -> mean-variance
    capital allocation across spreads
Daily, for the following 21 days:
    risk engine (rolling ADF / half-life drift) gates new entries ->
    signal state machine -> portfolio limits -> two-leg orders executed at
    the NEXT close with spread, impact, commission and partial fills
    (legging risk) -> borrow fees, financing, NAV, trade ledger.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .portfolio import allocate
from .risk import RiskEngine
from .selection import select_spreads
from .signals import SpreadState, build_path, insample_returns
from .universe import eligible


@dataclass
class Position:
    spread_id: str
    legs: tuple
    industry: str
    side: int
    entry_day: int
    entry_beta: np.ndarray
    target: np.ndarray            # target shares per leg
    held: np.ndarray              # shares actually held per leg
    notional: float
    entry_S: float = np.nan
    review: int = 0


@dataclass
class Result:
    variant: str
    daily: pd.DataFrame
    trades: pd.DataFrame
    round_trips: pd.DataFrame
    reviews: pd.DataFrame
    initial_nav: float
    meta: dict = field(default_factory=dict)


def round_trip_cost_log(legs_w, spread_bps, commission_frac=2e-4):
    """Approximate round-trip cost in spread (log) units per $1 of leg A."""
    gross = np.abs(legs_w).sum()
    return 2 * gross * (np.mean(spread_bps) / 2 / 1e4 + commission_frac)


class Desk:
    def __init__(self, data: dict, cfg: Config = Config(), seed: int = 0):
        self.cfg = cfg
        self.prices = data["prices"]
        self.logp = np.log(self.prices)
        self.meta = data["meta"].set_index("ticker").reindex(self.prices.columns)
        self.industry = self.meta["industry"]
        self.adv_usd = (self.prices * data["volume"]).rolling(63, min_periods=20).mean()
        self.adv_sh = data["volume"].rolling(63, min_periods=20).mean()
        self.sigma = np.log(self.prices).diff().rolling(63, min_periods=20).std()
        self.seed = seed
        self.col = {t: i for i, t in enumerate(self.prices.columns)}
        self._selection_cache = {}
        self.mcap = data.get("mcap")                # point-in-time market caps (real data)

    # ------------------------------------------------------------------ review
    def review(self, r: int, variant: str):
        cfg = self.cfg
        F = cfg.selection.formation_days
        if r not in self._selection_cache:
            elig = eligible(self.prices, self.adv_usd, self.meta, r - 1, cfg, self.mcap)
            lp = self.logp.iloc[r - F:r][elig]
            spreads, diag = select_spreads(lp, self.industry[elig], cfg.selection)
            self._selection_cache[r] = (spreads, diag)
        spreads, diag = self._selection_cache[r]
        hi = min(r + cfg.portfolio.review_every_days, len(self.prices))
        paths, legs_lp, rules, ins = {}, {}, {}, {}
        for sp in spreads:
            idx = [self.col[t] for t in sp.legs]
            lp = self.logp.values[r - F:hi + 1, idx] if hi + 1 <= len(self.prices) else self.logp.values[r - F:, idx]
            paths[sp.name] = build_path(lp, sp, variant, F, cfg.signal)
            legs_lp[sp.name] = lp
        # ---- fit entry thresholds on the formation window (training only)
        lo = F - 252
        grid = cfg.signal.ou_k_grid if variant == "kalman_ou" else cfg.signal.entry_grid
        best, best_sr, best_rets = None, -np.inf, None
        for g in grid:
            rets = {}
            for sp in spreads:
                cost = round_trip_cost_log(paths[sp.name].beta[F - 1], self.meta.loc[list(sp.legs), "spread_bps"].values)
                rule = {"type": "ou", "k": g, "cost": cost} if variant == "kalman_ou" else {"type": "z", "entry": g}
                rets[sp.name] = insample_returns(paths[sp.name], legs_lp[sp.name], rule, lo, F, cfg.signal, cost)
            if not rets:
                break
            agg = np.mean(list(rets.values()), axis=0)
            sr = agg.mean() / agg.std() if agg.std() > 0 else -np.inf
            if sr > best_sr:
                best, best_sr, best_rets = g, sr, rets
        for sp in spreads:
            cost = round_trip_cost_log(paths[sp.name].beta[F - 1], self.meta.loc[list(sp.legs), "spread_bps"].values)
            rules[sp.name] = ({"type": "ou", "k": best, "cost": cost} if variant == "kalman_ou"
                              else {"type": "z", "entry": best})
        alloc = allocate(spreads, best_rets or {}, paths, F, cfg) if spreads else {}
        return spreads, paths, rules, alloc, diag, best

    # --------------------------------------------------------------------- run
    def run(self, variant: str, start: str | None = None, end: str | None = None) -> Result:
        cfg, cc, pc = self.cfg, self.cfg.costs, self.cfg.portfolio
        rng = np.random.default_rng(self.seed)
        dates = self.prices.index
        t0 = dates.searchsorted(pd.Timestamp(start or cfg.backtest_start))
        t1 = len(dates) if end is None else dates.searchsorted(pd.Timestamp(end))
        P = self.prices.values
        spr_bps = self.meta["spread_bps"].values
        fee = (self.meta["borrow_fee"].fillna(cc.gc_borrow_fee)).values
        risk = RiskEngine(cfg.risk)

        nav0 = pc.initial_nav
        cash = nav0
        positions: dict[str, Position] = {}
        states: dict[str, SpreadState] = {}
        decisions: list = []          # decisions taken at close t, executed at t+1
        carry_orders: list = []       # partially filled remainders
        daily, ledger, trips, reviews, pnl_rows, z_rows = [], [], [], [], [], []
        current = None
        F = cfg.selection.formation_days

        for t in range(t0, t1):
            d = dates[t]
            px = P[t]
            # ---- 0. mark-to-market P&L per spread (book held since yesterday)
            if t > t0:
                dpx = px - P[t - 1]
                for p in positions.values():
                    if np.any(p.held != 0):
                        idx = [self.col[tk] for tk in p.legs]
                        legs = p.held * dpx[idx]
                        pnl_rows.append((d, p.spread_id, p.industry, float(legs.sum()), float(legs[0]),
                                         float(np.abs(p.held * P[t - 1][idx]).sum())))
            # ---- 1. financing and borrow on yesterday's book
            held = self._stock_shares(positions)
            mv = np.nan_to_num(held * px)
            borrow = float((np.where(mv < 0, -mv, 0) * fee).sum() / 252)
            fin = cash * cc.cash_rate / 252
            cash += fin - borrow
            # ---- 2. execute orders decided at the previous close (+ remainders)
            comm = sprc = imp = 0.0
            orders = carry_orders + decisions
            carry_orders, decisions = [], []
            for od in orders:
                pos = positions.get(od["spread_id"])
                if pos is None:
                    continue
                for j, tk in enumerate(pos.legs):
                    i = self.col[tk]
                    q = od["qty"][j]
                    if q == 0:
                        continue
                    fill = q
                    if od.get("first", True) and rng.random() < cc.partial_fill_prob:
                        fill = float(np.trunc(float(q) * cc.partial_fill_fraction))
                        rem = np.zeros(len(pos.legs))
                        rem[j] = q - fill
                        carry_orders.append({"spread_id": pos.spread_id, "qty": rem, "first": False,
                                             "reason": od["reason"]})
                    if fill == 0:
                        continue
                    c = abs(fill) * cc.commission_per_share
                    s = abs(fill) * px[i] * spr_bps[i] / 2 / 1e4
                    part = abs(fill) / max(self.adv_sh.values[t, i], 1)
                    im = cc.impact_coef * self.sigma.values[t, i] * np.sqrt(part) * abs(fill) * px[i]
                    cash -= fill * px[i] + c + s + im
                    pos.held[j] += fill
                    comm, sprc, imp = comm + c, sprc + s, imp + im
                    ledger.append({"date": d, "spread_id": pos.spread_id, "ticker": tk, "shares": fill,
                                   "price": px[i], "notional": fill * px[i], "commission": c,
                                   "spread_cost": s, "impact": im, "reason": od["reason"]})
            # remove closed positions once flat
            for sid in [k for k, p in positions.items() if p.side == 0 and np.all(p.held == 0)
                        and not any(o["spread_id"] == k for o in carry_orders)]:
                del positions[sid]

            nav = cash + float(np.nansum(self._stock_shares(positions) * px))
            # ---- 3. monthly review (uses data up to yesterday)
            if current is None or t >= current["until"]:
                spreads, paths, rules, alloc, diag, thr = self.review(t, variant)
                current = {"r": t, "until": t + pc.review_every_days, "paths": paths, "rules": rules,
                           "alloc": alloc, "spreads": {s.name: s for s in spreads}}
                risk.reset(spreads, paths, F)
                reviews.append({"date": d, "n_candidates": len(diag),
                                "n_fdr_pass": int(diag["fdr_pass"].sum()) if len(diag) else 0,
                                "n_selected": len(spreads), "n_allocated": len(alloc),
                                "threshold": thr, "spreads": ";".join(alloc)})
                # positions in spreads that were dropped are closed
                for sid, pos in positions.items():
                    if pos.side != 0 and sid not in alloc:
                        decisions.append(self._close(pos, "deselected"))
                        trips.append(self._trip(pos, t, "deselected", nav))
                        pos.side = 0
                        states.pop(sid, None)
            # ---- 4. signals at today's close
            k = t - current["r"] + F                     # index inside the path arrays
            gross_now = float(np.nansum(np.abs(self._stock_shares(positions, target=True) * px)))
            for sid, x in current["alloc"].items():
                path, rule = current["paths"][sid], current["rules"][sid]
                if k >= len(path.S):
                    continue
                st = states.setdefault(sid, SpreadState())
                pos = positions.get(sid)
                if pos is not None and pos.side != 0:
                    st.side, st.entry_day = pos.side, pos.entry_day - current["r"] + F
                allow = risk.allow_entry(sid, k)
                zval = path.z[k] if rule["type"] == "z" else (
                    (path.S[k] - path.ou.theta) / path.ou.sigma_eq if path.ou is not None and path.ou.valid else np.nan)
                z_rows.append((d, sid, float(zval), bool(allow)))
                side, ev = st.decide(k, path, rule, allow, cfg.signal)
                sp = current["spreads"][sid]
                if ev == "entry" and pos is not None:
                    continue                           # previous trade still unwinding
                if ev == "entry":
                    ok, why = self._limits_ok(sp, x, nav, gross_now, positions, px)
                    if not ok:
                        continue
                    notional = x * nav
                    w = path.beta[k]
                    idx = [self.col[tk] for tk in sp.legs]
                    tgt = np.round(side * w * notional / px[idx])
                    pos = Position(sid, sp.legs, sp.industry, side, t, w.copy(), tgt,
                                   np.zeros(len(sp.legs)), notional, path.S[k])
                    positions[sid] = pos
                    st.side, st.entry_day = side, k
                    decisions.append({"spread_id": sid, "qty": tgt.copy(), "reason": "entry"})
                    gross_now += float(np.abs(tgt * px[idx]).sum())
                elif ev is not None and pos is not None and pos.side != 0:
                    decisions.append(self._close(pos, ev))
                    trips.append(self._trip(pos, t, ev, nav))
                    pos.side = 0
                    st.side = 0
                elif pos is not None and pos.side != 0 and sp.kind == "pair" and variant != "static_ols_z":
                    # daily hedge-ratio update: re-hedge leg B if beta moved > tol
                    b_new, b_old = path.beta[k][1], pos.entry_beta[1]
                    if abs(b_new - b_old) > self.cfg.signal.hedge_rebalance_tol * abs(b_old):
                        i_b = self.col[sp.legs[1]]
                        tgt_b = np.round(pos.side * b_new * pos.notional / px[i_b])
                        dq = np.array([0.0, tgt_b - pos.target[1]])
                        pos.target[1], pos.entry_beta = tgt_b, path.beta[k].copy()
                        decisions.append({"spread_id": sid, "qty": dq, "reason": "rehedge"})

            stock_sh = self._stock_shares(positions)
            mvs = np.nan_to_num(stock_sh * px)
            daily.append({"date": d, "nav": nav, "cash": cash, "gross": float(np.abs(mvs).sum()),
                          "net": float(mvs.sum()), "n_active": sum(p.side != 0 for p in positions.values()),
                          "commission": comm, "spread_cost": sprc, "impact": imp,
                          "borrow": borrow, "financing": fin})

        daily = pd.DataFrame(daily).set_index("date")
        daily["ret"] = daily["nav"].pct_change().fillna(daily["nav"].iloc[0] / nav0 - 1)
        spread_pnl = pd.DataFrame(pnl_rows, columns=["date", "spread_id", "industry", "pnl",
                                                     "pnl_leg_a", "gross_notional"])
        return Result(variant, daily, pd.DataFrame(ledger), pd.DataFrame(trips),
                      pd.DataFrame(reviews), nav0,
                      meta={"spread_pnl": spread_pnl, "risk_log": list(risk.log),
                            "z": pd.DataFrame(z_rows, columns=["date", "spread_id", "z", "entry_allowed"])})

    # ---------------------------------------------------------------- helpers
    def _stock_shares(self, positions, target=False):
        out = np.zeros(len(self.col))
        for p in positions.values():
            v = p.target if target else p.held
            if target and p.side == 0:
                continue
            for j, tk in enumerate(p.legs):
                out[self.col[tk]] += v[j]
        return out

    def _close(self, pos: Position, reason: str):
        q = -pos.target.copy()
        pos.target = np.zeros_like(pos.target)
        # also cancel/offset anything still unfilled: close what is held + pending target
        return {"spread_id": pos.spread_id, "qty": q, "reason": reason, "close": True}

    def _trip(self, pos, t, reason, nav):
        return {"spread_id": pos.spread_id, "industry": pos.industry, "side": pos.side,
                "entry_date": self.prices.index[pos.entry_day], "exit_signal_date": self.prices.index[t],
                "holding_days": t - pos.entry_day, "exit_reason": reason, "notional": pos.notional}

    def _limits_ok(self, sp, x, nav, gross_now, positions, px):
        pc = self.cfg.portfolio
        active = [p for p in positions.values() if p.side != 0]
        if len(active) >= pc.max_active:
            return False, "max_active"
        w = np.abs(sp.weights)
        add_gross = x * nav * w.sum()
        if gross_now + add_gross > pc.max_gross * nav:
            return False, "gross"
        ind_gross = sum(float(np.abs(p.target * px[[self.col[t] for t in p.legs]]).sum())
                        for p in active if p.industry == sp.industry)
        if ind_gross + add_gross > pc.max_sector_share_of_gross * pc.max_gross * nav:
            return False, "sector"
        stock_net = np.nan_to_num(self._stock_shares(positions, target=True) * px)
        for j, tk in enumerate(sp.legs):
            uses = sum(tk in p.legs for p in active)
            if uses >= pc.max_names_per_stock:
                return False, "duplicate"
            if abs(stock_net[self.col[tk]]) + x * nav * w[j] > pc.max_stock_net * nav:
                return False, "stock_concentration"
        return True, ""
