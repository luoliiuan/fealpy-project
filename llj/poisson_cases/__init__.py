"""
Custom Poisson benchmark cases.

This module contains user-defined Poisson test cases
that are not included in fealpy.
"""

from .exp0013 import Exp0013
from .exp0014 import Exp0014

__all__ = [
    "Exp0013","Exp0014",
]
