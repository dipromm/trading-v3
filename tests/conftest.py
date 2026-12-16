import pytest

from trader.config import load_config
from trader.data.synthetic import make_prices, make_series


@pytest.fixture
def cfg(tmp_path):
    return load_config(overrides={"paths": {"data_dir": str(tmp_path / "data")}})


@pytest.fixture
def synth():
    return make_prices()


@pytest.fixture
def series():
    return make_series()
