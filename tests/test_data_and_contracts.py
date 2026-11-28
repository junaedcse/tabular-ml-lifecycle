import pandas as pd

from shiprisk.contracts import validate
from shiprisk.data import generate


def test_generator_is_seeded_and_drifts() -> None:
    a, b = generate(200, 8, seed=1), generate(200, 8, seed=1)
    pd.testing.assert_frame_equal(a, b)
    before = a[a.month < 7]
    after = a[a.month >= 7]
    assert after.weather_severity.mean() > before.weather_severity.mean()
    assert (after.carrier == "Laurentian").mean() > (before.carrier == "Laurentian").mean()


def test_contract_passes_clean_and_blocks_bad(df: pd.DataFrame) -> None:
    assert validate(df).ok
    bad = df.head(100).copy()
    bad.loc[bad.index[:3], "carrier"] = "Nope"
    bad.loc[bad.index[:2], "weight_kg"] = -1
    bad.loc[:, "warehouse_load_pct"] = float("nan")
    rep = validate(bad.drop(columns=["promised_days"]))
    msgs = " ".join(rep.errors)
    assert not rep.ok
    for needle in ("carrier", "weight_kg", "warehouse_load_pct", "promised_days: missing"):
        assert needle in msgs
    assert validate(df.assign(distance_km="x")).errors
