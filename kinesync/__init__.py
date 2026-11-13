"""KineSync: align electrophysiology, video and pose tracking recorded during behavior."""

__version__ = "0.2.0"


def _configure_pyqtgraph():
    import pyqtgraph as pg
    # Images are rows x columns, as numpy holds them. Lines are drawn as
    # separate segments: drawing a long trace with gaps (NaN) as one path
    # crashes Qt 6.12 (access violation in QPainter::drawPath).
    pg.setConfigOptions(imageAxisOrder="row-major", segmentedLineMode="on")


_configure_pyqtgraph()
