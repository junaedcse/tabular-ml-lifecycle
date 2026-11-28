from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest

from shiprisk.data import generate

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"


@pytest.fixture(scope="session")
def df() -> pd.DataFrame:
    return generate(n_per_month=700, months=9, seed=3)


@pytest.fixture
def tracking(tmp_path: Path) -> Iterator[str]:
    yield f"sqlite:///{tmp_path}/mlflow.db"
