"""Linear unit conversion through a base unit per dimension."""

# factor to the dimension's base unit (metre, kilogram, second)
DIMENSIONS = {
    "length": {"mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0, "in": 0.0254, "ft": 0.3048,
               "mi": 1609.344},
    "mass": {"mg": 1e-6, "g": 0.001, "kg": 1.0, "t": 1000.0, "lb": 0.45359237,
             "oz": 0.028349523125},
    "time": {"ms": 0.001, "s": 1.0, "min": 60.0, "h": 3600.0, "d": 86400.0},
}


class UnitError(ValueError):
    """An unknown unit, or a conversion between different dimensions."""


def units() -> list[str]:
    """Every known unit symbol, sorted."""
    return sorted(u for table in DIMENSIONS.values() for u in table)


def dimension_of(unit: str) -> str:
    """The dimension of a unit symbol; UnitError when unknown."""
    for name, table in DIMENSIONS.items():
        if unit in table:
            return name
    raise UnitError(f"unknown unit {unit!r}")


def convert(value: float, src: str, dst: str) -> float:
    """``value`` in ``src`` expressed in ``dst``; UnitError for unknown or incompatible units."""
    a, b = dimension_of(src), dimension_of(dst)
    if a != b:
        raise UnitError(f"cannot convert {a} ({src}) to {b} ({dst})")
    table = DIMENSIONS[a]
    return value * table[src] / table[dst]
