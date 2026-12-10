import sys
import warnings
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from statarb.config import Config, DataConfig  # noqa: E402
from statarb.data.synthetic import generate_market  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return Config(data=replace(DataConfig(), stocks_per_industry=14, end="2017-06-30", seed=5),
                  backtest_start="2016-02-01")


@pytest.fixture(scope="session")
def data(cfg):
    return generate_market(cfg.data)


@pytest.fixture(scope="session")
def desk_run(data, cfg):
    from statarb.backtest import Desk
    desk = Desk(data, cfg, seed=1)
    return desk, desk.run("kalman_z", end="2017-01-31")
