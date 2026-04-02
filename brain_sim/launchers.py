"""Console-script entry points.

These wrappers avoid importing the full GUI stack when using headless tools.
"""

from __future__ import annotations


def gui_main() -> None:
    from .gui3 import main as _main

    _main()


def replay_main() -> None:
    from .replay import main as _main

    _main()
