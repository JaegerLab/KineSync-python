"""Start KineSync:  python -m kinesync [start folder]

The launcher has one button per module. It stays open while you work;
Bring All to Top never raises it."""
from __future__ import annotations

import sys

import pyqtgraph as pg
from PySide6.QtWidgets import QApplication, QGridLayout, QPushButton, QWidget

from .session import MODULE_NAMES, Session
from .windows import MenuWindow, open_module


class Launcher(MenuWindow):
    is_launcher = True

    def __init__(self):
        super().__init__()
        self.setWindowTitle("KineSync")
        self.build_menus([("Open", None, None), ("Save", None, None)], session_enabled=False)
        w = QWidget()
        grid = QGridLayout(w)
        grid.setContentsMargins(20, 20, 20, 20)
        for i, name in enumerate(("video", "ephys", "pose", "behav")):
            b = QPushButton(MODULE_NAMES[name])
            b.setMinimumSize(140, 60)
            b.clicked.connect(lambda _=False, n=name: self.open_module(n))
            grid.addWidget(b, i // 2, i % 2)
        self.setCentralWidget(w)
        self.resize(400, 200)

    def open_module(self, name: str):
        return open_module(name)


def main(argv=None):
    argv = sys.argv if argv is None else argv
    pg.setConfigOptions(imageAxisOrder="row-major")
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("KineSync")
    if len(argv) > 1:
        Session.instance().default_path = argv[1]
    launcher = Launcher()
    launcher.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
