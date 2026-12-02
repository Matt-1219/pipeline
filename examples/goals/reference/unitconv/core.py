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


# ---- reference solution of examples/goals/unitconv-temperature.json (not shown to any model)
import re as _re

_TEMPERATURE = {"C": (1.0, 273.15), "F": (5 / 9, 273.15 - 32 * 5 / 9), "K": (1.0, 0.0)}
_ZERO = {"K": 0.0, "C": -273.15, "F": -459.67}
_QUANTITY = _re.compile(r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*([A-Za-z]+)$")

_linear_dimension_of = dimension_of
_linear_convert = convert


def dimension_of(unit: str) -> str:  # noqa: F811
    if unit in _TEMPERATURE:
        return "temperature"
    return _linear_dimension_of(unit)


def units() -> list[str]:  # noqa: F811
    return sorted([u for table in DIMENSIONS.values() for u in table] + list(_TEMPERATURE))


def convert(value: float, src: str, dst: str) -> float:  # noqa: F811
    a, b = dimension_of(src), dimension_of(dst)
    if a != b:
        raise UnitError(f"cannot convert {a} ({src}) to {b} ({dst})")
    if a != "temperature":
        return _linear_convert(value, src, dst)
    if value < _ZERO[src] - 1e-9:
        raise UnitError(f"{value} {src} is below absolute zero")
    if src == dst:
        return value
    if src == "C":
        kelvin = value + 273.15
    elif src == "F":
        kelvin = (value - 32) * 5 / 9 + 273.15
    else:
        kelvin = value
    kelvin = max(kelvin, 0.0)
    if dst == "K":
        return kelvin
    celsius = kelvin - 273.15
    return celsius if dst == "C" else celsius * 9 / 5 + 32


def parse_quantity(text: str) -> tuple[float, str]:
    m = _QUANTITY.match(str(text).strip())
    if not m:
        raise UnitError(f"not a quantity: {text!r}")
    dimension_of(m[2])
    return float(m[1]), m[2]


def format_quantity(value: float, unit: str, digits: int = 2) -> str:
    dimension_of(unit)
    if not 0 <= digits <= 10:
        raise ValueError("digits must be between 0 and 10")
    return f"{format(value, f'.{digits}f')} {unit}"
