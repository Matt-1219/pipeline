import math

import pytest

from unitconv import UnitError, convert, dimension_of, units


def test_length_round_trip():
    assert convert(1500, "m", "km") == 1.5
    assert math.isclose(convert(convert(3.0, "mi", "ft"), "ft", "mi"), 3.0)


def test_mass_and_time():
    assert math.isclose(convert(1, "lb", "g"), 453.59237)
    assert convert(2, "h", "min") == 120


def test_dimension_and_unknown_units():
    assert dimension_of("kg") == "mass"
    with pytest.raises(UnitError):
        dimension_of("furlong")


def test_incompatible_dimensions_are_refused():
    with pytest.raises(UnitError):
        convert(1, "kg", "m")


def test_units_are_sorted_and_complete():
    listed = units()
    assert listed == sorted(listed) and "km" in listed and "oz" in listed
