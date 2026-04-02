"""Qt widgets for embedding matplotlib plots.

The rest of the GUI must remain functional if matplotlib is not installed.
We keep matplotlib imports lazy and local to the widget to avoid import errors.
"""

from __future__ import annotations

from typing import Optional, Tuple

from PyQt5.QtWidgets import QLabel, QVBoxLayout, QWidget


def _has_matplotlib() -> bool:
    try:
        import matplotlib  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


class PlotCanvas(QWidget):
    """A QWidget that hosts a matplotlib FigureCanvas, if available.

    When matplotlib is not installed, this widget becomes a friendly placeholder.
    """

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._enabled = _has_matplotlib()
        self.figure = None
        self.axes = None
        self._canvas = None

        lay = QVBoxLayout()
        lay.setContentsMargins(0, 0, 0, 0)
        self.setLayout(lay)

        if not self._enabled:
            msg = QLabel(
                "Plotting is disabled because matplotlib is not installed.\n"
                "Install with: pip install -e .[analytics]"
            )
            msg.setWordWrap(True)
            lay.addWidget(msg)
            return

        # Lazy imports only if enabled
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas  # type: ignore
        from matplotlib.figure import Figure  # type: ignore

        fig = Figure(figsize=(6, 4), dpi=100)
        ax = fig.add_subplot(111)

        self.figure = fig
        self.axes = ax
        canvas = FigureCanvas(fig)
        self._canvas = canvas
        lay.addWidget(canvas)

    def clear(self) -> None:
        if not self._enabled or self.figure is None:
            return
        self.figure.clf()
        self.axes = self.figure.add_subplot(111)
        if self._canvas is not None:
            self._canvas.draw_idle()

    def draw(self) -> None:
        if self._canvas is not None:
            self._canvas.draw_idle()

    def enabled(self) -> bool:
        return bool(self._enabled)

    def fig_ax(self) -> Tuple[Optional[object], Optional[object]]:
        return self.figure, self.axes
