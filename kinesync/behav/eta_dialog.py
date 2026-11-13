"""Event-Triggered Average window (port of +Behav/eta_GUI.m and plot_eta.m):
parameters, Plot, a history of runs kept with the behavior data, z-score
display, delete / clear, pop out."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsPathItem
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QHBoxLayout,
                               QMessageBox, QPushButton, QSpinBox, QVBoxLayout)

from .. import styles
from ..session import Session
from .eta import METHOD_NAMES, METHODS, EtaError, band_label, display, eta, label

ORDER = ["none", "global", "random_time", "isi_shuffle", "dither"]


class _Band(QGraphicsPathItem):
    """A filled band between two curves, built point by point. (pyqtgraph's
    FillBetweenItem crashes Qt 6.12 when painted.) It answers the legend
    like a fill: the legend draws a filled square in its brush."""

    def __init__(self, path, brush):
        super().__init__(path)
        self.setBrush(brush)
        self.setPen(QPen(Qt.NoPen))
        self.opts = {"brush": brush, "pen": None, "fillLevel": 0, "symbol": None,
                     "antialias": False, "name": None}

    def setVisible(self, v):
        super().setVisible(v)


def _band_item(t, upper, lower, brush):
    poly = QPolygonF([QPointF(float(a), float(b)) for a, b in zip(t, upper)] +
                     [QPointF(float(a), float(b)) for a, b in zip(t[::-1], lower[::-1])])
    path = QPainterPath()
    path.addPolygon(poly)
    path.closeSubpath()
    return _Band(path, brush)


def plot_eta(plot: pg.PlotItem, result: dict):
    """Draw one result: control band and mean, ETA, centre line, peak and
    trough times, legend."""
    plot.clear()
    if plot.legend is None:
        plot.addLegend(offset=(-10, 10))
    plot.legend.clear()
    y, m, sd, z = display(result)
    t = np.asarray(result["t"], float)
    c = styles.ETA
    control = result["method"] != "none"
    if control:
        n = result["n_std"]
        if z:
            upper, lower = np.full_like(t, n), np.full_like(t, -n)
        else:
            upper, lower = m + n * sd, m - n * sd
        # the band is a filled path: Qt cannot fill through NaN, so lags
        # without a control value get a band of zero width
        ok = np.isfinite(upper) & np.isfinite(lower)
        mid = np.where(np.isfinite(m), m, 0.0)
        upper, lower = np.where(ok, upper, mid), np.where(ok, lower, mid)
        band = _band_item(t, upper, lower, pg.mkBrush(*c, 38))
        plot.addItem(band)
        mean = plot.plot(t, m, pen=pg.mkPen(c, style=Qt.DashLine))
        plot.legend.addItem(band, band_label(result["method"], n))
        plot.legend.addItem(mean, "control mean")
    line = plot.plot(t, y, pen=pg.mkPen(c, width=1.5))
    if control:
        plot.legend.addItem(line, "ETA")
    plot.addItem(pg.InfiniteLine(0, angle=90, pen=pg.mkPen(c, style=Qt.DotLine)))
    dev = y - m
    if np.any(np.isfinite(dev)):
        for k, anchor in ((int(np.nanargmax(dev)), (0.5, 1)), (int(np.nanargmin(dev)), (0.5, 0))):
            txt = pg.TextItem(f"{t[k]:.3f} s", color=c, anchor=anchor)
            txt.setPos(t[k], y[k])
            plot.addItem(txt)
    for side in ("bottom", "left"):
        plot.getAxis(side).enableAutoSIPrefix(False)
    plot.setLabel("bottom", "t (s)")
    plot.setLabel("left", "Amplitude (std)" if z else "Amplitude")
    plot.setTitle(label(result))
    plot.enableAutoRange()


class EtaDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.session = Session.instance()
        self.setWindowTitle("Event-Triggered Average")
        self.resize(640, 500)
        self.quiet = False
        root = QVBoxLayout(self)
        row = QHBoxLayout()
        self.max_lag = QDoubleSpinBox(decimals=2, minimum=0.01, maximum=1e4, value=0.5)
        self.max_lag.setPrefix("Max Lag: ")
        self.max_lag.setSuffix(" s")
        self.max_lag.setToolTip("Half-window width for ETA (seconds)")
        row.addWidget(self.max_lag)
        self.method = QComboBox()
        for m in ORDER:
            self.method.addItem(METHOD_NAMES[m], m)
        self.method.setCurrentIndex(ORDER.index("dither"))
        self.method.setToolTip("Method of random control")
        self.method.currentIndexChanged.connect(self._grey_out)
        row.addWidget(self.method, 1)
        self.n_rep = QSpinBox(minimum=1, maximum=100000, value=100)
        self.n_rep.setPrefix("nRep: ")
        self.n_rep.setToolTip("Number of repetitions for random control")
        row.addWidget(self.n_rep)
        self.offset = QDoubleSpinBox(decimals=1, minimum=0.1, maximum=1e4, value=1)
        self.offset.setPrefix("Offset: ")
        self.offset.setSuffix(" s")
        self.offset.setToolTip("Random dither shift within [-offset, offset) (seconds)")
        row.addWidget(self.offset)
        self.zscore = QCheckBox("Z-Score")
        self.zscore.setToolTip("Plot-time z-score (does not change stored data)")
        self.zscore.toggled.connect(self._zscore_changed)
        row.addWidget(self.zscore)
        b = QPushButton("Plot")
        f = b.font()
        f.setBold(True)
        b.setFont(f)
        b.clicked.connect(self.run)
        row.addWidget(b)
        root.addLayout(row)
        self.plot = pg.PlotWidget(background="w")
        self.plot.setMenuEnabled(False)
        root.addWidget(self.plot, 1)
        row = QHBoxLayout()
        self.runs = QComboBox()
        self.runs.setPlaceholderText("(no runs yet)")
        self.runs.currentIndexChanged.connect(self._run_selected)
        row.addWidget(self.runs, 1)
        for text, tip, fn in (("🗑", "Delete selected", self.delete_run), ("⃠", "Clear all", self.clear_all),
                              ("💾", "Save figure (PNG, JPG, TIF, SVG, PDF)", self.save_figure)):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.setFixedWidth(40)
            b.clicked.connect(fn)
            row.addWidget(b)
        root.addLayout(row)
        self._rebuild_runs()
        self._grey_out()
        if self.runs.count():
            self.runs.setCurrentIndex(self.runs.count() - 1)

    @property
    def results(self) -> list[dict]:
        return self.session.behav.eta

    def _grey_out(self, *_):
        m = self.method.currentData()
        control = m != "none"
        self.n_rep.setEnabled(control and m != "global")
        self.zscore.setEnabled(control)
        self.offset.setEnabled(control and m == "dither")

    def _tell(self, msg):
        self.last_message = msg
        if not self.quiet:
            QMessageBox.warning(self, "Event-Triggered Average", msg)

    def _rebuild_runs(self):
        self.runs.blockSignals(True)
        self.runs.clear()
        if self.session.behav is not None:
            self.runs.addItems([label(r) for r in self.results])
        self.runs.blockSignals(False)

    # ---- compute ---------------------------------------------------------------------
    def run(self):
        s = self.session
        g, rec = s.behav, s.ephys
        if g is None:
            return self._tell("No behavior data loaded.")
        if rec is None or not rec.has_data():
            return self._tell("No ephys data loaded. Load ephys data first.")
        if not g.events_current():
            return self._tell("Events are not current. Recalculate the selected body part first.")
        src = rec.current_source()
        ch = min(rec.selected_channel, src.n_channels - 1)
        idx = np.asarray(g.selected.events.get(g.selection["event"], []), int)
        event_t = g.t[idx]

        def confirm(seconds):
            if self.quiet:
                return "continue"
            box = QMessageBox(QMessageBox.Question, "Long Computation Warning",
                              f"Estimated computation time: {seconds:.1f} seconds\n\nContinue with "
                              f"'{self.method.currentText()}'?\nOr use the fast 'global' control instead?",
                              parent=self)
            cont = box.addButton("Continue", QMessageBox.AcceptRole)
            glob = box.addButton("Use Global", QMessageBox.AcceptRole)
            box.addButton("No Control", QMessageBox.RejectRole)
            box.exec()
            return "continue" if box.clickedButton() is cont else "global" if box.clickedButton() is glob else "none"

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            result = eta(src.channel(ch), np.asarray(src.t), event_t, self.max_lag.value(),
                         self.method.currentData(), self.n_rep.value(), self.offset.value(),
                         self.zscore.isChecked(), 3.0, confirm=confirm)
        except EtaError as e:
            return self._tell(str(e))
        finally:
            QApplication.restoreOverrideCursor()
        result.update(bodypart_name=g.selected.name, event_name=g.selection["event"],
                      trace_name={"x": "X", "y": "Y", "speed": "Speed"}[g.selection["trace"]],
                      ephys_type=src.label, ephys_chan=ch, ephys_chan_name=rec.channel_labels()[ch])
        self.results.append(result)
        self._rebuild_runs()
        self.runs.setCurrentIndex(len(self.results) - 1)
        if result["removed"] and not self.quiet:
            QMessageBox.information(self, "Event-Triggered Average",
                                    f"{result['removed']} event times were outside the recording and left out.")

    # ---- history ------------------------------------------------------------------------
    def _run_selected(self, i):
        if self.session.behav is None or not 0 <= i < len(self.results):
            self.plot.getPlotItem().clear()
            self.plot.setTitle("")
            return
        r = self.results[i]
        for w in (self.max_lag, self.zscore, self.n_rep, self.offset, self.method):
            w.blockSignals(True)
        self.max_lag.setValue(r["max_lag"])
        self.zscore.setChecked(bool(r["zscore"]))
        self.n_rep.setValue(int(r["n_rep"]))
        self.offset.setValue(r["offset"])
        if r["method"] in METHODS:
            self.method.setCurrentIndex(ORDER.index(r["method"]))
        for w in (self.max_lag, self.zscore, self.n_rep, self.offset, self.method):
            w.blockSignals(False)
        self._grey_out()
        plot_eta(self.plot.getPlotItem(), r)

    def _zscore_changed(self, on):
        i = self.runs.currentIndex()
        if self.session.behav is None or not 0 <= i < len(self.results):
            return
        r = self.results[i]
        if bool(r["zscore"]) != on:
            r["zscore"] = bool(on)
            plot_eta(self.plot.getPlotItem(), r)
            self.runs.setItemText(i, label(r))

    def delete_run(self):
        i = self.runs.currentIndex()
        if not 0 <= i < len(self.results):
            return
        del self.results[i]
        self._rebuild_runs()
        if self.results:
            self.runs.setCurrentIndex(min(i, len(self.results) - 1))
        else:
            self._run_selected(-1)

    def clear_all(self):
        if self.session.behav is None:
            return
        self.results.clear()
        self._rebuild_runs()
        self._run_selected(-1)

    def save_figure(self):
        from ..widgets import save_figure
        i = self.runs.currentIndex()
        if not 0 <= i < len(self.results):
            return
        r = self.results[i]
        name = f"ETA_{r['bodypart_name']}_{r['event_name']}_{r['ephys_chan_name']}".replace(",", "").replace(" ", "_")
        save_figure(self, self.plot, name)
