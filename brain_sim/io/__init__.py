"""I/O helpers.

This package contains safe loaders for run artifacts.

Security policy:
- Run directories may be untrusted input.
- We avoid pickle-based numpy loading by default.
"""

from .safe_np import SafeNpzLoadError, safe_np_load

__all__ = ["safe_np_load", "SafeNpzLoadError"]
