"""Module windows and their shared menus.

File:   <the window's own items> | Load session, Save session | Close, Exit all
Window: Ephys, Video, Pose, Behavior (open tool windows listed below their
        module) | Open All, Bring All to Top

Shortcuts: Ctrl+O Open, Ctrl+S Save, Ctrl+W Close, Ctrl+E Ephys, Ctrl+I Video,
Ctrl+P Pose, Ctrl+B Behavior, Ctrl+A Open All, Ctrl+T Bring All to Top.
"""
from __future__ import annotations

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox, QWidget

from .session import MODULE_NAMES, MODULES, Session

SHORTCUTS = {"ephys": "Ctrl+E", "video": "Ctrl+I", "pose": "Ctrl+P", "behav": "Ctrl+B"}
INDENT = "      "


def settings() -> QSettings:
    return QSettings("KineSync", "KineSync")


def module_class(name: str):
    if name == "video":
        from .video.viewer import VideoViewer
        return VideoViewer
    if name == "ephys":
        from .ephys.viewer import EphysViewer
        return EphysViewer
    if name == "pose":
        from .pose.viewer import PoseViewer
        return PoseViewer
    if name == "behav":
        from .behav.viewer import BehavViewer
        return BehavViewer
    raise ValueError(f"Unknown module: {name}")


def open_module(name: str):
    """Open a module window, or bring it to the front if it is open."""
    s = Session.instance()
    win = s.windows.get(name)
    if win is None:
        win = module_class(name)()
        s.windows[name] = win
        win.show()
        s.windows_changed.emit()
    raise_window(win)
    return win


def raise_window(w: QWidget):
    if w.isMinimized():
        w.showNormal()
    w.show()
    w.raise_()
    w.activateWindow()


def open_windows():
    """[(module, window, is_sub)] in module order, each followed by its tool windows."""
    s = Session.instance()
    out = []
    for m in MODULES:
        w = s.windows.get(m)
        if w is None:
            continue
        out.append((m, w, False))
        for sub in w.sub_windows():
            out.append((m, sub, True))
    return out


def bring_all_to_front(invoking: QWidget | None = None):
    """Raise every module and tool window; the invoking window last. The
    launcher is never raised."""
    for _, w, _ in open_windows():
        if w is not invoking:
            raise_window(w)
    if invoking is not None and not getattr(invoking, "is_launcher", False):
        raise_window(invoking)


def exit_all(parent: QWidget | None, confirm: bool = True):
    if confirm and QMessageBox.question(parent, "Exit all", "Close all KineSync windows?") != QMessageBox.Yes:
        return
    s = Session.instance()
    s.closing_all = True
    try:
        for _, w, sub in open_windows():
            if not sub:
                w.close()
        for w in QApplication.topLevelWidgets():
            if getattr(w, "is_launcher", False):
                w.close()
    finally:
        s.closing_all = False
    s.reset()


class MenuWindow(QMainWindow):
    """A window with the KineSync File and Window menus."""

    is_launcher = False
    module = ""

    def __init__(self):
        super().__init__()
        self.session = Session.instance()
        self.setAttribute(Qt.WA_DeleteOnClose, False)

    def build_menus(self, items, session_enabled: bool = True):
        """items: [(label, callback or None, shortcut or None)]; a None callback
        shows the item greyed out."""
        bar = self.menuBar()
        self.file_menu = bar.addMenu("&File")
        for label, fn, key in items:
            act = self.file_menu.addAction(label)
            if fn is None:
                act.setEnabled(False)
            else:
                act.triggered.connect(lambda _=False, fn=fn: fn())
            if key:
                act.setShortcut(QKeySequence(key))
        self.file_menu.addSeparator()
        from . import session_io
        self.file_menu.addAction("Load session…", lambda: session_io.load_session_dialog(self))
        act = self.file_menu.addAction("Save session…", lambda: session_io.save_session_dialog(self))
        act.setEnabled(session_enabled)
        self.file_menu.addSeparator()
        act = self.file_menu.addAction("Close", self.close)
        act.setShortcut(QKeySequence("Ctrl+W"))
        self.file_menu.addAction("Exit all", lambda: exit_all(self))
        self.window_menu = bar.addMenu("&Window")
        self.rebuild_window_menu()
        self.session.windows_changed.connect(self.rebuild_window_menu)

    def rebuild_window_menu(self):
        menu = self.window_menu
        menu.clear()
        windows = open_windows()
        for m in MODULES:
            act = QAction(MODULE_NAMES[m], menu)
            act.setCheckable(True)
            act.setChecked(m in self.session.windows)
            act.setShortcut(QKeySequence(SHORTCUTS[m]))
            act.triggered.connect(lambda _=False, m=m: open_module(m))
            menu.addAction(act)
            for mod, w, sub in windows:
                if mod == m and sub:
                    a = QAction(INDENT + w.windowTitle(), menu)
                    a.setCheckable(True)
                    a.setChecked(True)
                    a.triggered.connect(lambda _=False, w=w: raise_window(w))
                    menu.addAction(a)
        menu.addSeparator()
        act = menu.addAction("Open All", lambda: [open_module(m) for m in MODULES])
        act.setShortcut(QKeySequence("Ctrl+A"))
        act = menu.addAction("Bring All to Top", lambda: bring_all_to_front(self))
        act.setShortcut(QKeySequence("Ctrl+T"))

    def closeEvent(self, event):
        try:
            self.session.windows_changed.disconnect(self.rebuild_window_menu)
        except (RuntimeError, TypeError):
            pass
        super().closeEvent(event)


class ModuleWindow(MenuWindow):
    """A module window: its position is remembered, closing asks first when
    it holds data, and its tool windows close with it."""

    default_size = (1000, 520)

    def __init__(self):
        super().__init__()
        self.resize(*self.default_size)
        geometry = settings().value(f"geometry/{self.module}")
        if geometry is not None:
            self.restoreGeometry(geometry)

    def sub_windows(self) -> list[QWidget]:
        """Open tool windows (shown in the Window menu)."""
        return []

    def has_data(self) -> bool:
        return self.session.has(self.module)

    def cleanup(self):
        """Disconnect from the session and clear the module's data."""

    def closeEvent(self, event):
        s = self.session
        if not s.closing_all and self.has_data():
            name = f"KineSync {MODULE_NAMES[self.module]}"
            if QMessageBox.question(self, "Close", f"Close {name}?") != QMessageBox.Yes:
                event.ignore()
                return
        settings().setValue(f"geometry/{self.module}", self.saveGeometry())
        for w in list(self.sub_windows()):
            w.close()
        self.cleanup()
        if s.windows.get(self.module) is self:
            del s.windows[self.module]
        super().closeEvent(event)
        s.windows_changed.emit()
        self.deleteLater()
