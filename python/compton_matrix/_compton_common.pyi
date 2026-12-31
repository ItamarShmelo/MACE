"""
Shared types for Compton scattering kernel modules
"""
from __future__ import annotations
__all__: list[str] = ['ComptonResult']
class ComptonResult:
    """
    Value and error estimates of a kernel evaluation.  A failed evaluation has the value 0 and both error estimates equal to 1.
    """
    @property
    def estimated_abs_error(self) -> float:
        ...
    @property
    def estimated_rel_error(self) -> float:
        ...
    @property
    def terms_used(self) -> int:
        ...
    @property
    def value(self) -> float:
        ...
