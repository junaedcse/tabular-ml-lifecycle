"""Data contracts: validate a batch before it can train or be scored.

A lightweight, dependency-free take on Great Expectations / pandera: typed column
specs, ranges, allowed categories and null budgets, producing a machine-readable report.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from shiprisk.data import CARRIERS, REGIONS, SERVICE


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str  # "num" | "cat" | "bool" | "int"
    min: float | None = None
    max: float | None = None
    allowed: tuple[str, ...] | None = None
    max_null_frac: float = 0.0


CONTRACT: tuple[Column, ...] = (
    Column("carrier", "cat", allowed=tuple(CARRIERS)),
    Column("origin_region", "cat", allowed=tuple(REGIONS)),
    Column("dest_region", "cat", allowed=tuple(REGIONS)),
    Column("service_level", "cat", allowed=tuple(SERVICE)),
    Column("distance_km", "num", 0, 20000),
    Column("weight_kg", "num", 0, 5000),
    Column("warehouse_load_pct", "num", 0, 100, max_null_frac=0.05),
    Column("weather_severity", "num", 0, 10),
    Column("ship_weekday", "int", 0, 6),
    Column("is_holiday_week", "bool"),
    Column("promised_days", "int", 1, 30),
)


@dataclass
class ValidationReport:
    rows: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate(df: pd.DataFrame, contract: tuple[Column, ...] = CONTRACT) -> ValidationReport:
    rep = ValidationReport(len(df))
    for col in contract:
        if col.name not in df:
            rep.errors.append(f"{col.name}: missing column")
            continue
        s = df[col.name]
        null_frac = float(s.isna().mean())
        if null_frac > col.max_null_frac:
            rep.errors.append(f"{col.name}: {null_frac:.1%} nulls > budget {col.max_null_frac:.0%}")
        elif null_frac > 0:
            rep.warnings.append(f"{col.name}: {null_frac:.1%} nulls (within budget)")
        vals = s.dropna()
        if col.allowed is not None:
            bad = set(vals.astype(str)) - set(col.allowed)
            if bad:
                rep.errors.append(f"{col.name}: unexpected categories {sorted(bad)[:5]}")
        if col.dtype in ("num", "int"):
            if not pd.api.types.is_numeric_dtype(vals):
                rep.errors.append(f"{col.name}: expected numeric")
                continue
            if col.min is not None and (vals < col.min).any():
                rep.errors.append(f"{col.name}: {(vals < col.min).sum()} values < {col.min}")
            if col.max is not None and (vals > col.max).any():
                rep.errors.append(f"{col.name}: {(vals > col.max).sum()} values > {col.max}")
    return rep
