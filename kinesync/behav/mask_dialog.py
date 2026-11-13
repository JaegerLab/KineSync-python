"""Edit Mask window (port of +Behav/mask_GUI.m): exclude periods from the
behavior analysis by thresholding any trace and by manual time rules.

Rules apply top to bottom, from <= t < to; later rules override earlier
ones. The trace rule (if a trace is imported) gives the starting mask.
The settings are kept with the behavior data (BehavData.mask_param).
"""
from __future__ import annotations

import os

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QGridLayout,
                               QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton, QTableWidget,
                               QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from .. import styles
from ..ephys.recording import ttl_stats
from ..mathutil import movmean, mround
from ..session import Session
from ..widgets import choose
from .events import smooth_speed

IMPORT_SOURCES = ["from Behavior", "from Pose", "from Ephys", "from File"]


def default_state() -> dict:
    return dict(rules=[], next_id=1, trace=np.zeros(0), trace_time=np.zeros(0), trace_source="",
                trace_units="", trace_interp="linear", smooth_enabled=False, smooth_window=1.0,
                trace_operator=">", trace_threshold=0.0, import_source="from Behavior")


# ==========================================================================
# mask calculations (no GUI)
# ==========================================================================
def processed_units(state) -> str:
    return "cm/s" if state["trace_units"] == "pixels/frame" else state["trace_units"]


def processed_trace(state, behav_t, frame_rate, resolution):
    """The trace on the behavior frames, in its processed units, smoothed if set."""
    trace = np.asarray(state["trace"], float)
    time = np.asarray(state["trace_time"], float)
    if trace.size == 0:
        return trace, behav_t
    if state["trace_units"] == "pixels/frame":
        trace = trace * frame_rate / resolution
    target = np.asarray(behav_t, float)
    if time.size:
        if state["trace_interp"] == "previous":      # step data: last value at or before each frame
            k = np.searchsorted(time, target, side="right") - 1
            out = np.full(target.size, np.nan)
            ok = k >= 0
            out[ok] = trace[k[ok]]
            trace = out
        else:
            if time.size < 2:
                raise ValueError("A timestamped trace needs at least two samples.")
            trace = np.interp(target, time, trace, left=np.nan, right=np.nan)
    elif trace.size != target.size:
        raise ValueError(f"The trace has {trace.size} samples, the behavior data {target.size} frames.")
    if state["smooth_enabled"]:
        window = max(1, mround(state["smooth_window"] * frame_rate))
        missing = ~np.isfinite(trace)
        trace = movmean(trace, window, omitnan=True)
        trace[missing] = np.nan
    return trace, target


def trace_mask(state, behav_t, frame_rate, resolution):
    if np.asarray(state["trace"]).size == 0:
        return np.ones(len(behav_t), bool)
    trace, _ = processed_trace(state, behav_t, frame_rate, resolution)
    with np.errstate(invalid="ignore"):
        if state["trace_operator"] == ">":
            return trace > state["trace_threshold"]
        return trace < state["trace_threshold"]


def manual_mask(rules, time, initial):
    """Apply the enabled rules (from <= t < to) in order to an initial mask
    (one value per frame, or one value for all)."""
    time = np.asarray(time, float)
    mask = np.broadcast_to(np.asarray(initial, bool), time.shape).copy()
    for r in rules:
        if r["enabled"]:
            mask[(time >= r["from"]) & (time < r["to"])] = bool(r["value"])
    return mask


def combined_mask(state, behav_t, frame_rate, resolution):
    m = trace_mask(state, behav_t, frame_rate, resolution)
    return manual_mask(state["rules"], np.asarray(behav_t, float), m)


def digital_step_trace(channel, t0, t1):
    """A digital channel as a 0/1 step trace: (time, level). Before the first
    edge the opposite level; NaN after the recording ends."""
    times = np.concatenate([channel.rise, channel.fall])
    levels = np.concatenate([np.ones(len(channel.rise)), np.zeros(len(channel.fall))])
    order = np.argsort(times, kind="stable")
    times, levels = times[order], levels[order]
    start = 0.0 if levels.size == 0 else 1 - levels[0]
    if not np.isfinite(t0):
        t0 = times[0] - 1 if times.size else 0.0
    if times.size:
        t0 = min(t0, times[0])
    time = np.concatenate([[t0], times])
    level = np.concatenate([[start], levels])
    if np.isfinite(t1) and t1 > time[-1]:
        time = np.append(time, t1)
        level = np.append(level, np.nan)
    # edges at the same time: the last one wins
    rev = time[::-1]
    _, idx = np.unique(rev, return_index=True)
    keep = np.sort(time.size - 1 - idx)
    return time[keep], level[keep]


# ==========================================================================
# window
# ==========================================================================
class MaskDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.session = Session.instance()
        self.setWindowTitle("Edit Mask")
        self.resize(560, 560)
        self.quiet = False
        self.state = default_state()
        self.selected = -1
        self._restore()

        root = QVBoxLayout(self)
        tabs = QTabWidget()
        root.addWidget(tabs, 1)

        # ---- trace threshold tab
        tt = QWidget()
        g = QGridLayout(tt)
        self.import_box = QComboBox()
        self.import_box.addItems(IMPORT_SOURCES)
        g.addWidget(self.import_box, 0, 0)
        b = QPushButton("Import Trace")
        b.clicked.connect(self.import_trace)
        g.addWidget(b, 0, 1)
        self.smooth_check = QCheckBox("Smooth")
        self.smooth_check.toggled.connect(self._controls_changed)
        g.addWidget(self.smooth_check, 1, 0)
        self.smooth_window = QDoubleSpinBox(decimals=2, minimum=0.01, maximum=1e5, value=1)
        self.smooth_window.setPrefix("Smooth Window: ")
        self.smooth_window.setSuffix(" s")
        self.smooth_window.setKeyboardTracking(False)
        self.smooth_window.valueChanged.connect(self._controls_changed)
        g.addWidget(self.smooth_window, 1, 1)
        self.operator = QComboBox()
        self.operator.addItems([">", "<"])
        self.operator.currentIndexChanged.connect(self._controls_changed)
        g.addWidget(self.operator, 2, 0)
        self.threshold = QDoubleSpinBox(decimals=3, minimum=-1e9, maximum=1e9, value=0)
        self.threshold.setPrefix("Threshold: ")
        self.threshold.setKeyboardTracking(False)
        self.threshold.valueChanged.connect(self._controls_changed)
        g.addWidget(self.threshold, 2, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        g.addWidget(self.status, 3, 0, 1, 2)
        self.plot = pg.PlotWidget(background="w")
        self.plot.setMenuEnabled(False)
        self.plot.setLabel("bottom", "Time (s)")
        self.bad_curve = self.plot.plot(pen=pg.mkPen(styles.UNMASKED, width=1))
        self.good_curve = self.plot.plot(pen=pg.mkPen(styles.MASKED, width=1))
        for c in (self.bad_curve, self.good_curve):   # long traces: draw only what the pixels show
            c.setDownsampling(auto=True, method="peak")
            c.setClipToView(True)
        self.thresh_line = pg.InfiniteLine(angle=0, movable=False,
                                           pen=pg.mkPen(styles.MASK_PREVIEW_THRESH, style=Qt.DashLine))
        self.plot.addItem(self.thresh_line, ignoreBounds=True)
        g.addWidget(self.plot, 4, 0, 1, 2)
        g.setRowStretch(4, 1)
        tabs.addTab(tt, "Trace threshold")

        # ---- manual rules tab
        mt = QWidget()
        m = QVBoxLayout(mt)
        ed = QGridLayout()
        self.enabled_check = QCheckBox("Enabled", checked=True)
        ed.addWidget(self.enabled_check, 0, 0)
        self.from_box = QDoubleSpinBox(decimals=2, minimum=-1e9, maximum=1e9, value=0)
        self.from_box.setPrefix("From: ")
        self.from_box.setSuffix(" s")
        self.to_box = QDoubleSpinBox(decimals=2, minimum=-1e9, maximum=1e9, value=1)
        self.to_box.setPrefix("To: ")
        self.to_box.setSuffix(" s")
        self.value_box = QComboBox()
        self.value_box.addItems(["Good", "Bad"])
        ed.addWidget(self.from_box, 0, 1)
        ed.addWidget(self.to_box, 0, 2)
        ed.addWidget(self.value_box, 0, 3)
        self.sel_label = QLabel("No rule selected")
        ed.addWidget(self.sel_label, 1, 0, 1, 2)
        b = QPushButton("Add")
        b.clicked.connect(self.add_rule)
        ed.addWidget(b, 1, 2)
        self.update_btn = QPushButton("Update")
        self.update_btn.clicked.connect(self.update_rule)
        ed.addWidget(self.update_btn, 1, 3)
        m.addLayout(ed)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Enabled", "From", "To", "Value"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.itemSelectionChanged.connect(self._table_selected)
        self.table.itemChanged.connect(self._table_edited)
        m.addWidget(self.table, 1)
        bg = QGridLayout()
        self.up_btn = QPushButton("Move up")
        self.down_btn = QPushButton("Move down")
        self.dup_btn = QPushButton("Duplicate")
        self.del_btn = QPushButton("Delete")
        for i, (b, fn) in enumerate(((self.up_btn, lambda: self.move(-1)), (self.down_btn, lambda: self.move(1)),
                                     (self.dup_btn, self.duplicate), (self.del_btn, self.delete_rule))):
            b.clicked.connect(fn)
            bg.addWidget(b, 0, i)
        lab = QLabel("Applied top-to-bottom; later rules override earlier rules.")
        lab.setWordWrap(True)
        bg.addWidget(lab, 1, 0, 1, 2)
        b = QPushButton("Clear selection")
        b.clicked.connect(lambda: self.select(-1))
        bg.addWidget(b, 1, 2)
        b = QPushButton("Clear all")
        b.clicked.connect(self.clear_all)
        bg.addWidget(b, 1, 3)
        m.addLayout(bg)
        tabs.addTab(mt, "Manual rules")

        bottom = QHBoxLayout()
        for text, fn in (("Preview", self.preview), ("Generate Mask", self.generate), ("Cancel", self.reject)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            bottom.addWidget(b)
        root.addLayout(bottom)

        self._apply_state_to_ui()
        self.refresh_table()
        self.update_trace_view()

    # ---- state ---------------------------------------------------------------------
    def _restore(self):
        g = self.session.behav
        saved = g.mask_param if g is not None else None
        if not isinstance(saved, dict) or "rules" not in saved:
            return
        try:
            st = default_state()
            rules = [dict(id=int(r["id"]), enabled=bool(r["enabled"]), **{"from": float(r["from"])},
                          to=float(r["to"]), value=bool(r["value"])) for r in saved["rules"]]
            if any(not (np.isfinite(r["from"]) and np.isfinite(r["to"]) and r["from"] < r["to"]) for r in rules):
                return
            st["rules"] = rules
            st["next_id"] = max([r["id"] for r in rules], default=0) + 1
            for k in ("trace", "trace_time"):
                st[k] = np.asarray(saved.get(k, np.zeros(0)), float).ravel()
            for k in ("trace_source", "trace_units", "trace_interp", "trace_operator", "import_source"):
                if k in saved:
                    st[k] = str(saved[k])
            st["smooth_enabled"] = bool(saved.get("smooth_enabled", False))
            st["smooth_window"] = float(saved.get("smooth_window", 1.0))
            st["trace_threshold"] = float(saved.get("trace_threshold", 0.0))
            self.state = st
        except (KeyError, TypeError, ValueError):
            self.state = default_state()

    def _apply_state_to_ui(self):
        st = self.state
        for w in (self.smooth_check, self.smooth_window, self.operator, self.threshold):
            w.blockSignals(True)
        self.smooth_check.setChecked(st["smooth_enabled"])
        self.smooth_window.setValue(st["smooth_window"])
        self.smooth_window.setEnabled(st["smooth_enabled"])
        self.operator.setCurrentText(st["trace_operator"])
        self.threshold.setValue(st["trace_threshold"])
        if st["import_source"] in IMPORT_SOURCES:
            self.import_box.setCurrentText(st["import_source"])
        for w in (self.smooth_check, self.smooth_window, self.operator, self.threshold):
            w.blockSignals(False)

    def _capture(self):
        st = self.state
        st["smooth_enabled"] = self.smooth_check.isChecked()
        st["smooth_window"] = self.smooth_window.value()
        st["trace_operator"] = self.operator.currentText()
        st["trace_threshold"] = self.threshold.value()
        st["import_source"] = self.import_box.currentText()

    def _sync_public(self):
        self._capture()
        if self.session.behav is not None:
            self.session.behav.mask_param = self.state

    def _controls_changed(self, *_):
        self.smooth_window.setEnabled(self.smooth_check.isChecked())
        self._capture()
        self.update_trace_view()

    def _frame_rate(self):
        return self.session.frame_rate()[0]

    def _behav_t(self):
        g = self.session.behav
        if g is None or g.t.size == 0:
            raise ValueError("Import behavior data before editing a mask.")
        return g.t

    def _tell(self, msg):
        self.last_message = msg
        if not self.quiet:
            QMessageBox.warning(self, "Edit Mask", msg)

    # ---- importing a trace -------------------------------------------------------------
    def set_trace(self, trace, time, source, units="", interp="linear"):
        trace = np.asarray(trace, float).ravel()
        time = np.asarray(time, float).ravel()
        if trace.size == 0:
            raise ValueError("Trace data cannot be empty.")
        if np.any(np.isinf(trace)):
            raise ValueError("Trace data contains Inf values.")
        if time.size and (time.size != trace.size or not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0)):
            raise ValueError("The trace time must be finite, strictly increasing and match the trace.")
        self.state.update(trace=trace, trace_time=time, trace_source=source, trace_units=units, trace_interp=interp)
        self.update_trace_view()
        self._sync_public()

    def import_trace(self):
        try:
            src = self.import_box.currentText()
            if src == "from Behavior":
                self._import_behavior()
            elif src == "from Pose":
                self._import_pose()
            elif src == "from Ephys":
                self._import_ephys()
            else:
                self._import_file()
        except ValueError as e:
            self._tell(str(e))

    def _choose_part_trace(self, names, part=None, quantity=None):
        if part is None:
            sel = choose(self, names, "Select bodypart:", False)
            if not sel:
                return None, None
            part = sel[0]
        if quantity is None:
            sel = choose(self, ["X", "Y", "Speed"], f"Select trace of {names[part]}:", False)
            if not sel:
                return None, None
            quantity = ["X", "Y", "Speed"][sel[0]]
        return part, quantity

    def _import_behavior(self, part=None, quantity=None):
        g = self.session.behav
        if g is None:
            raise ValueError("Import behavior data first.")
        part, quantity = self._choose_part_trace(g.names, part, quantity)
        if part is None:
            return
        b = g.bodyparts[part]
        trace, units = {"X": (b.x, "cm"), "Y": (b.y, "cm"), "Speed": (b.speed, "cm/s")}[quantity]
        self.set_trace(trace, [], f"Behavior: {b.name} {quantity}", units)

    def _import_pose(self, part=None, quantity=None):
        s = self.session
        if s.pose is not None and s.pose.parts:
            names = s.pose.bodyparts
        elif s.behav is not None:
            names = s.behav.names
        else:
            raise ValueError("Import behavior or pose data first.")
        part, quantity = self._choose_part_trace(names, part, quantity)
        if part is None:
            return
        name = names[part]
        if s.pose is not None and s.pose.parts:
            x, y = s.pose.xy(name)
        else:
            b = s.behav.bodyparts[part]
            x, y = b.raw_x, b.raw_y
        trace, units = {"X": (x, "pixels"), "Y": (y, "pixels"),
                        "Speed": (smooth_speed(x, y, 1), "pixels/frame")}[quantity]
        self.set_trace(trace, [], f"Pose: {name} {quantity}", units)

    def _import_ephys(self, channel=None):
        rec = self.session.ephys
        if rec is None or not rec.digital:
            raise ValueError("Open an ephys recording with digital channels first.")
        if channel is None:
            sel = choose(self, [ttl_stats(c)[0] for c in rec.digital], "Select digital channel:", False)
            if not sel:
                return
            channel = sel[0]
        ch = rec.digital[channel]
        src = rec.current_source()
        t0, t1 = (float(src.t[0]), float(src.t[-1])) if src is not None and len(src.t) else (np.nan, np.nan)
        time, level = digital_step_trace(ch, t0, t1)
        if not self.session.is_synced() and not self.quiet:
            QMessageBox.warning(self, "Not synchronized", "Ephys is not synchronized: frame times are "
                                "frame / frame rate and may not match the ephys clock.")
        self.set_trace(level, time, f"Ephys: {ch.name}", "", "previous")

    def _import_file(self, filename=None):
        if filename is None:
            filename, _ = QFileDialog.getOpenFileName(
                self, "Select trace file", self.session.default_path,
                "Trace files (*.csv *.txt *.npy *.mat);;All files (*)")
        if not filename:
            return
        self.session.remember_path(filename)
        ext = os.path.splitext(filename)[1].lower()
        if ext == ".mat":
            from scipy.io import loadmat
            d = {k: v for k, v in loadmat(filename).items() if not k.startswith("__")}
            names = [k for k, v in d.items() if isinstance(v, np.ndarray) and v.dtype.kind in "biuf"
                     and (min(v.shape) == 1 or (v.ndim == 2 and v.shape[1] == 2))]
            if not names:
                raise ValueError("No numeric vector or N-by-2 matrix in the file.")
            sel = choose(self, names, "Select trace variable:", False)
            if not sel:
                return
            value = np.asarray(d[names[sel[0]]], float)
        elif ext == ".npy":
            value = np.load(filename)
        else:
            value = np.genfromtxt(filename, delimiter="," if ext == ".csv" else None)
            value = np.atleast_2d(value) if value.ndim == 1 and value.size > 0 else value
            if value.ndim == 2 and value.shape[0] == 1:
                value = value.T
            value = value[~np.all(np.isnan(value), axis=1)] if value.ndim == 2 else value
        if value.size == 0:
            raise ValueError("The selected file contains no numeric data.")
        if value.ndim == 1 or min(value.shape) == 1:
            self.set_trace(value.ravel(), [], f"File: {os.path.basename(filename)}")
        elif value.shape[1] == 2:
            self.set_trace(value[:, 1], value[:, 0], f"File: {os.path.basename(filename)}")
        else:
            raise ValueError("The file must contain one trace column or two columns [time, trace].")

    # ---- trace view --------------------------------------------------------------------
    def update_trace_view(self):
        st = self.state
        if st["trace"].size == 0:
            self.status.setText("No trace data loaded.")
            self.good_curve.setData([], [])
            self.bad_curve.setData([], [])
            self.plot.setTitle("No trace data loaded")
            self.thresh_line.setVisible(False)
            return
        units = f" {st['trace_units']}" if st["trace_units"] else ""
        pu = processed_units(st)
        text = (f"Samples: {st['trace'].size}\nRange: {np.nanmin(st['trace']):.6g} to "
                f"{np.nanmax(st['trace']):.6g}{units}\nRule: trace {st['trace_operator']} "
                f"{st['trace_threshold']:.6g}" + (f" {pu}" if pu else ""))
        text += (f"\nSmoothing: moving mean, {st['smooth_window']:.3g} s" if st["smooth_enabled"]
                 else "\nSmoothing: off")
        self.status.setText(text)
        try:
            g = self.session.behav
            trace, x = processed_trace(st, self._behav_t(), self._frame_rate(), g.resolution)
            good = trace_mask(st, x, self._frame_rate(), g.resolution)
        except ValueError as e:
            self.status.setText(text + f"\n{e}")
            return
        bad = ~good
        bad = bad | np.roll(bad, 1) | np.roll(bad, -1)
        self.good_curve.setData(x, np.where(good, trace, np.nan), connect="finite")
        self.bad_curve.setData(x, np.where(bad, trace, np.nan), connect="finite")
        self.thresh_line.setPos(st["trace_threshold"])
        self.thresh_line.setVisible(True)
        self.plot.setTitle(st["trace_source"])
        self.plot.setLabel("left", f"Trace ({pu})" if pu else "Trace")

    # ---- manual rules -----------------------------------------------------------------------
    def _read_editor(self):
        a, b = self.from_box.value(), self.to_box.value()
        if not a < b:
            raise ValueError("From must be less than To.")
        return dict(enabled=self.enabled_check.isChecked(), **{"from": a}, to=b,
                    value=self.value_box.currentText() == "Good")

    def add_rule(self, rule: dict | None = None):
        try:
            rule = rule or self._read_editor()
        except ValueError as e:
            self._tell(str(e))
            return
        rule = dict(rule, id=self.state["next_id"])
        self.state["next_id"] += 1
        self.state["rules"].append(rule)
        self.refresh_table()
        self.select(len(self.state["rules"]) - 1)

    def update_rule(self):
        if not 0 <= self.selected < len(self.state["rules"]):
            return
        try:
            r = self._read_editor()
        except ValueError as e:
            self._tell(str(e))
            return
        self.state["rules"][self.selected].update(r)
        self.refresh_table()
        self.select(self.selected)

    def move(self, step):
        i, rules = self.selected, self.state["rules"]
        j = i + step
        if not (0 <= i < len(rules) and 0 <= j < len(rules)):
            return
        rules[i], rules[j] = rules[j], rules[i]
        self.refresh_table()
        self.select(j)

    def duplicate(self):
        i, rules = self.selected, self.state["rules"]
        if not 0 <= i < len(rules):
            return
        rules.insert(i + 1, dict(rules[i], id=self.state["next_id"]))
        self.state["next_id"] += 1
        self.refresh_table()
        self.select(i + 1)

    def delete_rule(self):
        i, rules = self.selected, self.state["rules"]
        if not 0 <= i < len(rules):
            return
        del rules[i]
        self.refresh_table()
        self.select(min(i, len(rules) - 1))

    def clear_all(self):
        if not self.state["rules"]:
            return
        if not self.quiet and QMessageBox.question(self, "Clear rules", "Delete all manual mask rules?") \
                != QMessageBox.Yes:
            return
        self.state["rules"].clear()
        self.refresh_table()
        self.select(-1)

    def refresh_table(self):
        self.table.blockSignals(True)
        rules = self.state["rules"]
        self.table.setRowCount(len(rules))
        for i, r in enumerate(rules):
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            chk.setCheckState(Qt.Checked if r["enabled"] else Qt.Unchecked)
            self.table.setItem(i, 0, chk)
            for c, text in ((1, f"{r['from']:.2f}"), (2, f"{r['to']:.2f}"), (3, "Good" if r["value"] else "Bad")):
                item = QTableWidgetItem(text)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.table.setItem(i, c, item)
        self.table.blockSignals(False)
        self._sync_public()
        self._buttons()

    def select(self, i):
        rules = self.state["rules"]
        self.selected = i if 0 <= i < len(rules) else -1
        self.table.blockSignals(True)
        if self.selected >= 0:
            self.table.selectRow(self.selected)
            r = rules[self.selected]
            self.from_box.setValue(r["from"])
            self.to_box.setValue(r["to"])
            self.enabled_check.setChecked(r["enabled"])
            self.value_box.setCurrentText("Good" if r["value"] else "Bad")
            self.sel_label.setText(f"Selected rule {self.selected + 1} of {len(rules)}  [ID {r['id']}]")
        else:
            self.table.clearSelection()
            self.sel_label.setText("No rule selected")
        self.table.blockSignals(False)
        self._buttons()

    def _table_selected(self):
        rows = {i.row() for i in self.table.selectedItems()}
        self.select(min(rows) if rows else -1)

    def _table_edited(self, item):
        if item.column() == 0 and item.row() < len(self.state["rules"]):
            self.state["rules"][item.row()]["enabled"] = item.checkState() == Qt.Checked
            self._sync_public()

    def _buttons(self):
        n, i = len(self.state["rules"]), self.selected
        on = 0 <= i < n
        for b in (self.update_btn, self.dup_btn, self.del_btn):
            b.setEnabled(on)
        self.up_btn.setEnabled(on and i > 0)
        self.down_btn.setEnabled(on and i < n - 1)

    # ---- preview / generate -----------------------------------------------------------------
    def build_mask(self):
        self._capture()
        g = self.session.behav
        return combined_mask(self.state, self._behav_t(), self._frame_rate(), g.resolution)

    def preview(self):
        g = self.session.behav
        try:
            g.mask_temp = self.build_mask()
            if self.state["trace"].size:
                trace, t = processed_trace(self.state, g.t, self._frame_rate(), g.resolution)
                pu = processed_units(self.state)
                g.mask_temp_trace = dict(t=t, trace=trace,
                                         good=trace_mask(self.state, g.t, self._frame_rate(), g.resolution),
                                         threshold=self.state["trace_threshold"],
                                         label=f"Mask trace ({pu})" if pu else "Mask trace")
            else:
                g.mask_temp_trace = None
        except ValueError as e:
            self._tell(str(e))
            return
        self.session.mask_preview_changed.emit()

    def generate(self):
        g = self.session.behav
        try:
            g.mask = self.build_mask()
        except ValueError as e:
            self._tell(str(e))
            return
        g.mask_temp = g.mask_temp_trace = None
        self._sync_public()
        self.session.mask_changed.emit()
        self.accept()

    def done(self, result):
        g = self.session.behav
        if g is not None and (g.mask_temp is not None or g.mask_temp_trace is not None):
            g.mask_temp = g.mask_temp_trace = None
            self.session.mask_preview_changed.emit()
        super().done(result)
