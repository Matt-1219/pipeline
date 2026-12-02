"""unitconv: small, dependency-free unit conversion.

>>> convert(1500, "m", "km")
1.5
"""

from .core import DIMENSIONS, UnitError, convert, dimension_of, units

__all__ = ["DIMENSIONS", "UnitError", "convert", "dimension_of", "units"]
