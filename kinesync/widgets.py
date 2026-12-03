"""Small widgets shared by several windows."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox, QLabel,
                               QLineEdit, QListWidget, QMessageBox, QVBoxLayout)

from .session import Session

_SOURCE_TEXT = {
    "manual": "Typed in. Clear the box or type 0 for the automatic rate.",
    "sync": "From the synchronization (1 / median frame interval).",
    "video": "From the video file.",
    "none": "No video or synchronization: 1 frame per second.",
}


class FrameRateField(QLineEdit):
    """'Frame rate: … Hz' box, the same in every frame-based window. An
    automatic rate is shown in italics; typing a rate overrides it."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.session = Session.instance()
        self.setFixedWidth(150)
        self.editingFinished.connect(self._typed)
        self.session.info_changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        if self.isModified():          # the user is typing a rate
            return
        rate, source = self.session.frame_rate()
        self.setText(f"Frame rate: {rate:.6g} Hz")
        f = self.font()
        f.setItalic(source != "manual")
        self.setFont(f)
        self.setToolTip(_SOURCE_TEXT[source])

    def _typed(self):
        if not self.isModified():       # focus left without typing
            return
        self.setModified(False)
        text =self.text().lower().replace("frame rate:", "").replace("hz", "").strip()
        try:
            value = float(text) if text else 0.0
            self.session.set_frame_rate(value)
        except ValueError:
            pass
        self.clearFocus()
        self.refresh()


def choose(parent, labels: list[str], prompt: str, multiple: bool) -> list[int]:
    """List dialog; returns the selected indices, [] when cancelled. A single
    item is chosen without asking."""
    if len(labels) <= 1:
        return list(range(len(labels)))
    dlg = QDialog(parent)
    dlg.setWindowTitle("Open Ephys")
    lay = QVBoxLayout(dlg)
    lay.addWidget(QLabel(prompt))
    lst = QListWidget()
    lst.addItems(labels)
    if multiple:
        lst.setSelectionMode(QAbstractItemView.ExtendedSelection)
        lst.selectAll()
    else:
        lst.setCurrentRow(0)
    lay.addWidget(lst)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    lst.itemDoubleClicked.connect(lambda *_: dlg.accept())
    lay.addWidget(buttons)
    dlg.resize(420, 300)
    if dlg.exec() != QDialog.Accepted:
        return []
    return sorted(lst.row(i) for i in lst.selectedItems())


def ask_save_range(parent, what: str):
    """(ok, time_range): None for the full length, or the zoom window."""
    a, b = Session.instance().zoom
    box = QMessageBox(QMessageBox.Question, f"Save {what}",
                      f"Save the full length, or only the current zoom window ({a:.3f} to {b:.3f} s)?",
                      parent=parent)
    full = box.addButton("Full length", QMessageBox.AcceptRole)
    zoom = box.addButton("Zoom window", QMessageBox.AcceptRole)
    box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(full)
    box.exec()
    if box.clickedButton() is full:
        return True, None
    if box.clickedButton() is zoom:
        return True, (a, b)
    return False, None


def same_file(a: str, b: str) -> bool:
    import os
    return bool(a) and bool(b) and os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


FIGURE_FORMATS = ("PNG image (*.png);;JPEG image (*.jpg);;TIFF image (*.tif);;"
                  "SVG vector (*.svg);;PDF vector (*.pdf)")
_EXT = {"png": ".png", "jpeg": ".jpg", "tiff": ".tif", "svg": ".svg", "pdf": ".pdf"}


def export_figure(plot_widget, filename: str, scale: float = 2.0):
    """Save the plot as it is shown (all axes, legend, markers). PNG, JPG and
    TIF are images at `scale` x the screen size; SVG and PDF are vectors."""
    import os
    from PySide6.QtCore import QMarginsF, QRectF, QSizeF
    from PySide6.QtGui import QColor, QImage, QPageLayout, QPageSize, QPainter, QPdfWriter

    scene = plot_widget.scene()
    rect = plot_widget.getPlotItem().sceneBoundingRect()     # the plot and its axes, right axis included
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".svg":
        from PySide6.QtCore import QSize
        from PySide6.QtSvg import QSvgGenerator
        gen = QSvgGenerator()
        gen.setFileName(filename)
        gen.setSize(QSize(int(rect.width()), int(rect.height())))
        gen.setViewBox(QRectF(0, 0, rect.width(), rect.height()))
        gen.setTitle(os.path.splitext(os.path.basename(filename))[0])
        painter = QPainter(gen)
        scene.render(painter, QRectF(0, 0, rect.width(), rect.height()), rect)
        painter.end()
        return
    if ext == ".pdf":
        writer = QPdfWriter(filename)
        writer.setResolution(72)
        size = QSizeF(rect.width(), rect.height())
        writer.setPageLayout(QPageLayout(QPageSize(size, QPageSize.Point), QPageLayout.Portrait,
                                         QMarginsF(0, 0, 0, 0)))
        painter = QPainter(writer)
        scene.render(painter, QRectF(0, 0, rect.width(), rect.height()), rect)
        painter.end()
        return
    img = QImage(int(rect.width() * scale), int(rect.height() * scale), QImage.Format_RGB32)
    img.fill(QColor("white"))
    painter = QPainter(img)
    painter.setRenderHint(QPainter.Antialiasing)
    scene.render(painter, QRectF(0, 0, img.width(), img.height()), rect)
    painter.end()
    if not img.save(filename, quality=95 if ext in (".jpg", ".jpeg") else -1):
        raise OSError(f"Cannot write {filename}")


def save_figure(parent, plot_widget, name: str):
    """Ask for a file name and format, then save the plot."""
    import os
    from PySide6.QtWidgets import QFileDialog
    folder = Session.instance().default_path
    filename, chosen = QFileDialog.getSaveFileName(parent, "Save figure", os.path.join(folder, name + ".png"),
                                                   FIGURE_FORMATS)
    if not filename:
        return
    if not os.path.splitext(filename)[1]:
        key = chosen.split()[0].lower()
        filename += _EXT.get(key, ".png")
    try:
        export_figure(plot_widget, filename)
    except Exception as e:     # noqa: BLE001  shown to the user
        QMessageBox.warning(parent, "Save figure", f"Could not save the figure:\n{e}")
        return
    Session.instance().remember_path(filename)


def nav_buttons(parent, plot_widget, name: str, zoom, full_view, data_range):
    """The buttons under a time plot: 🔍+ 🔍- ⏪ ⏩ 🔄 💾.
    zoom(action) for 'in'/'out'; data_range() -> (first, last time) or None."""
    from PySide6.QtWidgets import QHBoxLayout, QPushButton
    vb = plot_widget.getPlotItem().getViewBox()

    def shift(direction):
        """Pan by half a zoom window."""
        rng = data_range()
        a, b = vb.viewRange()[0]
        w = b - a
        step = direction * w / 2
        a, b = a + step, b + step
        if rng is not None:                  # stop at the ends of the data, keeping the width
            lo, hi = rng
            if b > hi:
                a, b = hi - w, hi
            if a < lo:
                a, b = lo, lo + w
        Session.instance().set_zoom(a, b)

    row = QHBoxLayout()
    row.setSpacing(3)
    for text, tip, fn in (("🔍+", "Zoom in", lambda: zoom("in")),
                          ("🔍-", "Zoom out", lambda: zoom("out")),
                          ("⏪", "Back half a zoom window", lambda: shift(-1)),
                          ("⏩️", "Forward half a zoom window", lambda: shift(1)),
                          ("🔄", "Show everything", full_view),
                          ("💾", "Save figure (PNG, JPG, TIF, SVG, PDF)",
                           lambda: save_figure(parent, plot_widget, name))):
        b = QPushButton(text)
        b.setToolTip(tip)
        b.setFixedWidth(40 if text.startswith("🔍") else 32)
        b.clicked.connect(fn)
        row.addWidget(b)
    return row


def bold_label(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setStyleSheet("font-weight: bold")
    lab.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    return lab
