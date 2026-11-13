"""Behavior window: body-part x, y or speed with the analysis mask, a
threshold and the detected events; Edit Mask and Event Triggered Avg
(port of +Behav/behav_viewer.m)."""
from __future__ import annotations

import os

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QMessageBox,
                               QPushButton, QStackedWidget, QVBoxLayout, QWidget)

from .. import h5io, styles
from ..pose.data import PoseReadError, align_frames, read_pose
from ..timing import zoom_window
from ..widgets import FrameRateField, ask_save_range, choose, nav_buttons, same_file
from ..windows import ModuleWindow
from .data import BehavData, Bodypart, event_options, read_behav, save_behav

TRACE_LABELS = {"x": "X", "y": "Y", "speed": "Speed"}


class BehavViewer(ModuleWindow):
    module = "behav"
    default_size = (1100, 560)

    def __init__(self):
        super().__init__()
        s = self.session
        self.setWindowTitle("KineSync Behavior")
        self.mask_dialog = None
        self.eta_dialog = None
        self.quiet = False            # True: no message boxes (scripted checks)
        self._setting_range = False
        self._pose_prompt_pending = False
        self.build_menus([("Open…", self.open_behav, "Ctrl+O"), ("Import Pose…", self.import_pose, None),
                          ("Save…", self.save, "Ctrl+S")])

        central = QWidget()
        grid = QGridLayout(central)
        self.setCentralWidget(central)

        # row 0: info, frame rate, resolution, threshold, interval / near-zero, Edit Mask
        row = QHBoxLayout()
        self.info = QLabel("No behavior data")
        row.addWidget(self.info, 1)
        row.addWidget(FrameRateField())
        self.resolution = QDoubleSpinBox(decimals=2, minimum=0.01, maximum=1e5, value=30)
        self.resolution.setPrefix("Resolution: ")
        self.resolution.setSuffix(" px/cm")
        self.resolution.setKeyboardTracking(False)
        self.resolution.valueChanged.connect(self._resolution_changed)
        row.addWidget(self.resolution)
        self.thresh = QDoubleSpinBox(decimals=2, minimum=-1e9, maximum=1e9, value=10)
        self.thresh.setPrefix("Threshold: ")
        self.thresh.setSuffix(" cm")
        self.thresh.setKeyboardTracking(False)
        self.thresh.valueChanged.connect(self._thresh_changed)
        row.addWidget(self.thresh)
        self.param_stack = QStackedWidget()
        self.interval = QDoubleSpinBox(decimals=2, minimum=0.01, maximum=1e5, value=0.2)
        self.interval.setPrefix("Min interval: ")
        self.interval.setSuffix(" s")
        self.interval.setKeyboardTracking(False)
        self.interval.valueChanged.connect(self._interval_changed)
        self.near_zero = QLineEdit()
        self.near_zero.setPlaceholderText("Near-zero: auto")
        self.near_zero.editingFinished.connect(self._near_zero_changed)
        self.param_stack.addWidget(self.interval)
        self.param_stack.addWidget(self.near_zero)
        self.param_stack.setFixedWidth(170)
        row.addWidget(self.param_stack)
        b = QPushButton("Edit Mask")
        b.clicked.connect(self.open_mask)
        row.addWidget(b)
        grid.addLayout(row, 0, 0)
        self.trace_box = QComboBox()
        self.trace_box.addItems(["X", "Y", "Speed"])
        self.trace_box.currentIndexChanged.connect(self._trace_changed)
        grid.addWidget(self.trace_box, 0, 1)

        # plot
        self.plot = pg.PlotWidget(background="w")
        self.plot.setMenuEnabled(False)
        p = self.plot.getPlotItem()
        p.setLabel("bottom", "Time (s)")
        p.setLabel("left", "X (cm)")
        self.vb = p.getViewBox()
        self.vb.setMouseMode(pg.ViewBox.PanMode)
        self.timeline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(styles.TIMELINE))
        self.timeline.setZValue(-10)
        p.addItem(self.timeline, ignoreBounds=True)
        self.unmasked = p.plot(pen=pg.mkPen(styles.UNMASKED, width=1))
        self.masked = p.plot(pen=pg.mkPen(styles.MASKED, width=1))
        for c in (self.unmasked, self.masked):
            c.setDownsampling(auto=True, method="peak")
            c.setClipToView(True)
        self.thresh_line = pg.InfiniteLine(angle=0, movable=False,
                                           pen=pg.mkPen(styles.THRESH, width=1, style=Qt.DotLine))
        p.addItem(self.thresh_line, ignoreBounds=True)
        self.event_marker = pg.ScatterPlotItem(symbol="o", size=10, brush=None,
                                               pen=pg.mkPen(styles.EVENT, width=styles.EVENT_WIDTH))
        p.addItem(self.event_marker)
        # mask preview trace, right axis
        self.vb2 = pg.ViewBox(enableMenu=False)
        p.showAxis("right")
        p.scene().addItem(self.vb2)
        ax = p.getAxis("right")
        ax.linkToView(self.vb2)
        self.vb2.setXLink(self.vb)
        self.vb2.setMouseEnabled(x=False, y=False)
        self.mask_bad = pg.PlotDataItem(pen=pg.mkPen(styles.MASK_PREVIEW_BAD, width=1))
        self.mask_good = pg.PlotDataItem(pen=pg.mkPen(styles.MASK_PREVIEW_GOOD, width=1))
        self.mask_thresh = pg.InfiniteLine(angle=0, movable=False,
                                           pen=pg.mkPen(styles.MASK_PREVIEW_THRESH, style=Qt.DashLine))
        for item in (self.mask_bad, self.mask_good, self.mask_thresh):
            self.vb2.addItem(item)
        for c in (self.mask_bad, self.mask_good):
            c.setDownsampling(auto=True, method="peak")
            c.setClipToView(True)
        self.vb.sigResized.connect(lambda: self.vb2.setGeometry(self.vb.sceneBoundingRect()))
        ax.setVisible(False)
        self.vb.sigXRangeChanged.connect(self._range_changed)
        self.plot.scene().sigMouseClicked.connect(self._clicked)
        grid.addWidget(self.plot, 1, 0, 2, 1)

        # right: body parts, events, ETA, zoom
        side = QVBoxLayout()
        self.part_list = QListWidget()
        self.part_list.currentRowChanged.connect(self._part_changed)
        side.addWidget(self.part_list, 1)
        ev_row = QHBoxLayout()
        self.events_check = QCheckBox("Events", checked=True)
        self.events_check.toggled.connect(self._events_check_changed)
        self.event_count = QLabel("n = 0")
        ev_row.addWidget(self.events_check)
        ev_row.addWidget(self.event_count)
        side.addLayout(ev_row)
        self.event_list = QListWidget()
        self.event_list.currentTextChanged.connect(self._event_changed)
        side.addWidget(self.event_list, 1)
        self.eta_btn = QPushButton("Event Triggered Avg")
        self.eta_btn.clicked.connect(self.open_eta)
        side.addWidget(self.eta_btn)
        side.addLayout(nav_buttons(self, self.plot, "behavior", self._zoom, self.full_view, self._data_range))
        grid.addLayout(side, 1, 1, 2, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnMinimumWidth(1, 210)

        self._connections = [(s.time_changed, self.on_time), (s.zoom_changed, self.on_zoom),
                             (s.info_changed, self.recalculate), (s.mask_changed, self.recalculate),
                             (s.mask_preview_changed, self.draw_trace), (s.pose_changed, self._pose_changed)]
        for sig, fn in self._connections:
            sig.connect(fn)
        self._enable(False)
        if s.behav is not None:         # window re-opened, or a session loaded
            self.show_widgets()
            self.recalculate()

    def sub_windows(self):
        return [w for w in (self.mask_dialog, self.eta_dialog) if w is not None]

    def _enable(self, on: bool):
        for w in (self.part_list, self.events_check, self.event_list, self.eta_btn):
            w.setEnabled(on)

    def _tell(self, title, msg, warn=True):
        self.last_message = msg
        if not self.quiet:
            (QMessageBox.warning if warn else QMessageBox.information)(self, title, msg)

    # ---- import / open / save ---------------------------------------------------------
    def import_pose(self, filename: str | None = None, parts: list[str] | None = None):
        s = self.session
        if s.pose is not None and s.pose.parts and filename is None:
            names = s.pose.bodyparts
            arrays = s.pose.parts
            pose_file, source = s.pose.filename, "pose_module"   # follow later pose edits
        else:
            if not filename:
                filename, _ = QFileDialog.getOpenFileName(self, "Open pose file", s.default_path,
                                                          "Pose files (*.csv *.h5 *.mat)")
            if not filename:
                return
            s.remember_path(filename)
            try:
                pose = read_pose(filename)
                align_frames(pose, s.video.n_frames if s.video is not None else None)
            except (PoseReadError, OSError, ValueError) as e:
                self._tell("Import Pose", f"Cannot open {filename}:\n{e}")
                return
            names, arrays, pose_file, source = pose.bodyparts, pose.parts, filename, filename
        if parts is None:
            sel = choose(self, names, "Select body parts:", True)
            if not sel:
                return
            parts = [names[k] for k in sel]
        self._close_tools()
        g = BehavData([Bodypart(n, arrays[n][:, 0].copy(), arrays[n][:, 1].copy()) for n in parts],
                      source, pose_file)
        g.resolution = self.resolution.value()
        g.min_interval = self.interval.value()
        g.selection["trace"] = ["x", "y", "speed"][self.trace_box.currentIndex()]
        self._pose_prompt_pending = False
        s.behav = g
        self.show_widgets()
        self.recalculate()
        s.windows_changed.emit()

    def open_behav(self, filename: str | None = None):
        s = self.session
        if not filename:
            filename, _ = QFileDialog.getOpenFileName(self, "Open behavior file", s.default_path,
                                                      "KineSync behavior (*.h5)")
        if not filename:
            return
        try:
            g, saved_rate = read_behav(filename)
        except (h5io.FileFormatError, OSError, KeyError) as e:
            self._tell("Open behavior file", str(e))
            return
        s.remember_path(filename)
        self._close_tools()
        # follow pose edits again only if the Pose viewer has the same file open
        if g.source == "pose_module":
            files = [s.pose.filename, s.pose.source_file] if s.pose is not None else []
            if not g.filename or not any(same_file(g.filename, f) for f in files):
                g.source = filename
        g.display_name = g.source_file = filename
        self._pose_prompt_pending = False
        s.behav = g
        self.show_widgets()
        self.recalculate()
        s.windows_changed.emit()
        rate, _ = s.frame_rate()
        if abs(rate - saved_rate) > 1e-6 * max(1, saved_rate):
            self._tell("Frame rate differs", f"The behavior data was saved at {saved_rate:.4g} Hz; the "
                       f"current frame rate is {rate:.4g} Hz. Speeds and event times use the current rate.")

    def save(self, filename: str | None = None, time_range="ask"):
        g = self.session.behav
        if g is None:
            self._tell("Save", "There is no behavior data to save.")
            return
        if time_range == "ask":
            ok, time_range = ask_save_range(self, "Behavior")
            if not ok:
                return
        if filename is None:
            base = os.path.splitext(os.path.basename(g.filename))[0] if g.filename else "behav"
            filename, _ = QFileDialog.getSaveFileName(
                self, "Save behavior", os.path.join(self.session.default_path, base + "_behav.h5"),
                "KineSync behavior (*.h5)")
            if not filename:
                return
        if same_file(filename, g.filename) or same_file(filename, g.source_file):
            self._tell("Save refused", "That is a file this behavior data was read from. Choose another name.")
            return
        save_behav(filename, g, self.session.frame_rate()[0], time_range)
        self.session.remember_path(filename)
        g.display_name = filename
        self._title()

    def _close_tools(self):
        for w in self.sub_windows():
            w.close()

    # ---- widgets <-> model ---------------------------------------------------------------
    def show_widgets(self):
        g = self.session.behav
        sel = g.selection
        for w in (self.part_list, self.trace_box, self.resolution, self.interval, self.events_check):
            w.blockSignals(True)
        self.part_list.clear()
        self.part_list.addItems(g.names)
        self.part_list.setCurrentRow(sel["bodypart"])
        self.trace_box.setCurrentIndex(["x", "y", "speed"].index(sel["trace"]))
        self.resolution.setValue(g.resolution)
        self.interval.setValue(g.min_interval)
        self.events_check.setChecked(bool(sel["show"]))
        for w in (self.part_list, self.trace_box, self.resolution, self.interval, self.events_check):
            w.blockSignals(False)
        self._enable(True)
        self._title()

    def _title(self):
        g = self.session.behav
        shown = (g.display_name or g.filename) if g is not None else ""
        self.setWindowTitle("KineSync Behavior" + (f": {shown}" if shown else ""))

    def _fill_events(self):
        g = self.session.behav
        options = event_options(g.selection["trace"])
        self.event_list.blockSignals(True)
        self.event_list.clear()
        self.event_list.addItems(options)
        self.event_list.setCurrentRow(options.index(g.selection["event"]) if g.selection["event"] in options else 0)
        self.event_list.blockSignals(False)

    # ---- calculations ----------------------------------------------------------------------
    def recalculate(self, *_):
        """Speeds, trace, events (the time base or the mask changed)."""
        g = self.session.behav
        self._title()
        if g is None:
            return
        rate, _ = self.session.frame_rate()
        g.compute_speeds(rate, self.session.frame_times(g.n_frames))
        if g.mask.size != g.n_frames:
            g.mask = np.ones(g.n_frames, bool)
        self.draw_trace()
        self.calc_events()

    def calc_events(self):
        g = self.session.behav
        if g is None:
            return
        g.events_valid = False
        rate, _ = self.session.frame_rate()
        try:
            g.compute_events(rate)
        except Exception as e:     # noqa: BLE001  events stay invalid; tell the user
            self.session.behav_changed.emit()
            self._tell("Events", f"Event detection failed: {e}")
            return
        self._fill_events()
        self._update_param_field()
        self.draw_events()

    def draw_trace(self, *_):
        g = self.session.behav
        if g is None:
            for c in (self.masked, self.unmasked, self.mask_good, self.mask_bad):
                c.setData([], [])
            return
        trace = g.selection["trace"]
        v = g.selected.trace(trace)
        mask = np.asarray(g.current_mask(), bool)
        unmask = ~mask
        unmask = unmask | np.concatenate([[unmask[0]], unmask[:-1]]) | np.concatenate([unmask[1:], [unmask[-1]]])
        self.unmasked.setData(g.t, np.where(unmask, v, np.nan), connect="finite")
        self.masked.setData(g.t, np.where(mask, v, np.nan), connect="finite")
        th = g.threshold()
        self.thresh.blockSignals(True)
        self.thresh.setValue(th)
        self.thresh.setSuffix(" cm/s" if trace == "speed" else " cm")
        self.thresh.blockSignals(False)
        self.thresh_line.setPos(th)
        self.plot.getPlotItem().setLabel("left", "Speed (cm/s)" if trace == "speed" else f"{trace.upper()} (cm)")
        self.info.setText(f"Frames: {g.n_frames}, {np.count_nonzero(g.mask)} in the mask\n"
                          f"Duration: {np.nanmax(g.t) if g.t.size else 0:.2f} s")
        # mask preview trace on the right axis
        tp = g.mask_temp_trace
        ax = self.plot.getPlotItem().getAxis("right")
        if tp is not None and len(tp["trace"]) == g.t.size:
            good = np.asarray(tp["good"], bool)
            bad = ~good
            bad = bad | np.concatenate([[bad[0]], bad[:-1]]) | np.concatenate([bad[1:], [bad[-1]]])
            self.mask_good.setData(tp["t"], np.where(good, tp["trace"], np.nan), connect="finite")
            self.mask_bad.setData(tp["t"], np.where(bad, tp["trace"], np.nan), connect="finite")
            self.mask_thresh.setPos(tp["threshold"])
            self.mask_thresh.setVisible(True)
            ax.setVisible(True)
            ax.setLabel(tp["label"])
            self.vb2.enableAutoRange(axis="y")
        else:
            self.mask_good.setData([], [])
            self.mask_bad.setData([], [])
            self.mask_thresh.setVisible(False)
            ax.setVisible(False)
        self.on_time(self.session.current_time)

    def draw_events(self):
        """Own markers, then tell the other viewers to redraw theirs."""
        g = self.session.behav
        ev = g.current_events() if g is not None else None
        if ev is not None:
            v = g.selected.trace(g.selection["trace"])
            self.event_marker.setData(ev["t"], v[ev["idx"]])
            self.event_count.setText(f"n = {len(ev['idx'])}")
        else:
            self.event_marker.setData([], [])
            n = len(g.selected.events.get(g.selection["event"], [])) if g is not None and g.events_current() else 0
            self.event_count.setText(f"n = {n}")
        self.session.behav_changed.emit()

    def _update_param_field(self):
        """One cell: Near-zero for onset/offset, Min interval for peak/valley,
        unused (greyed) for rising/falling."""
        g = self.session.behav
        ev = g.selection["event"]
        rest = ev in ("onset", "offset")
        self.param_stack.setCurrentIndex(1 if rest else 0)
        self.interval.setEnabled(ev not in ("rising", "falling"))
        if rest:
            b = g.selected
            manual = np.isfinite(b.thresh.get("near_zero", np.nan))
            v = b.near_zero_threshold
            self.near_zero.setText(f"{v:.2f}" if np.isfinite(v) else "")
            f = self.near_zero.font()
            f.setItalic(not manual)
            self.near_zero.setFont(f)
            self.near_zero.setToolTip(b.near_zero_status)
            self.near_zero.setPlaceholderText("Near-zero: none found" if not np.isfinite(v) else "Near-zero")

    # ---- user changes ------------------------------------------------------------------------
    def _part_changed(self, row):
        g = self.session.behav
        if g is None or row < 0:
            return
        g.selection["bodypart"] = row
        g.events_valid = False
        self.draw_trace()
        self.calc_events()

    def _trace_changed(self, i):
        g = self.session.behav
        if g is None:
            return
        g.selection["trace"] = ["x", "y", "speed"][i]
        g.events_valid = False
        self.draw_trace()
        self.calc_events()

    def _event_changed(self, name):
        g = self.session.behav
        if g is None or not name:
            return
        g.selection["event"] = name
        self._update_param_field()
        self.draw_events()

    def _events_check_changed(self, on):
        g = self.session.behav
        if g is None:
            return
        g.selection["show"] = bool(on)
        self.draw_events()

    def _thresh_changed(self, value):
        g = self.session.behav
        if g is None:
            return
        g.selected.thresh[g.selection["trace"]] = float(value)
        self.thresh_line.setPos(value)
        self.calc_events()

    def _interval_changed(self, value):
        g = self.session.behav
        if g is None:
            return
        g.min_interval = float(value)
        self.calc_events()

    def _near_zero_changed(self):
        g = self.session.behav
        if g is None:
            return
        text = self.near_zero.text().strip()
        try:
            value = float(text) if text else np.nan
        except ValueError:
            self._update_param_field()
            return
        g.selected.thresh["near_zero"] = value
        self.calc_events()

    def _resolution_changed(self, value):
        g = self.session.behav
        if g is None:
            return
        g.resolution = float(value)
        self.recalculate()

    # ---- tool windows ------------------------------------------------------------------------
    def open_mask(self):
        from .mask_dialog import MaskDialog
        if self.session.behav is None:
            return
        if self.mask_dialog is None:
            self.mask_dialog = MaskDialog(self)
            self.mask_dialog.finished.connect(self._mask_closed)
            self.mask_dialog.show()
            self.session.windows_changed.emit()
        self.mask_dialog.raise_()
        self.mask_dialog.activateWindow()

    def _mask_closed(self, *_):
        self.mask_dialog = None
        self.session.windows_changed.emit()

    def open_eta(self):
        from .eta_dialog import EtaDialog
        if self.session.behav is None:
            return
        if self.eta_dialog is None:
            self.eta_dialog = EtaDialog(self)
            self.eta_dialog.finished.connect(self._eta_closed)
            self.eta_dialog.show()
            self.session.windows_changed.emit()
        self.eta_dialog.raise_()
        self.eta_dialog.activateWindow()

    def _eta_closed(self, *_):
        self.eta_dialog = None
        self.session.windows_changed.emit()

    # ---- follow edits in the Pose viewer ----------------------------------------------------------
    def _pose_changed(self, kind: str):
        g, pose = self.session.behav, self.session.pose
        if self._pose_prompt_pending or g is None or g.source != "pose_module" or pose is None:
            return
        if kind not in ("open", "edit", "commit"):
            return
        changed = g.names if kind == "open" else [n for n in [pose.selected] if n in g.names]
        if not changed:
            return
        self._pose_prompt_pending = True
        what = ("A new pose file was opened in the Pose viewer." if kind == "open"
                else f"Pose data changed for: {', '.join(changed)}.")
        box = QMessageBox(QMessageBox.Question, "Pose changed",
                          f"{what}\n\nUpdate the behavior body parts from the Pose viewer, or keep the copy "
                          "imported earlier?\nUpdate also includes any pose changes made while this message "
                          "is open.", parent=self)
        update = box.addButton("Update", QMessageBox.AcceptRole)
        box.addButton("Keep", QMessageBox.RejectRole)
        box.setModal(False)
        box.setWindowModality(Qt.NonModal)

        def answered(_):
            self._pose_prompt_pending = False
            if box.clickedButton() is update:
                self.update_from_pose()
        box.finished.connect(answered)
        box.show()
        self._pose_box = box

    def update_from_pose(self):
        """Copy every imported body part again from the Pose viewer, keeping
        the thresholds, then recalculate."""
        g, pose = self.session.behav, self.session.pose
        if g is None:
            return
        if pose is None or not pose.parts:
            self._tell("Update", "The Pose viewer has no data. The behavior body parts were kept.")
            return
        n_old = g.n_frames
        missing = [b.name for b in g.bodyparts if b.name not in pose.parts]
        notes = []
        if missing:
            notes.append(f"Not found in the pose data, kept unchanged: {', '.join(missing)}.")
        if pose.n_frames != n_old and missing:
            self._tell("Update failed", f"The pose data has {pose.n_frames} frames, the behavior data {n_old}, "
                       "and some body parts are missing. Import Pose again instead.")
            return
        for b in g.bodyparts:
            if b.name in pose.parts:
                b.raw_x = pose.parts[b.name][:, 0].copy()
                b.raw_y = pose.parts[b.name][:, 1].copy()
        if pose.n_frames != n_old:
            g.mask = np.ones(pose.n_frames, bool)
            g.mask_temp = g.mask_temp_trace = None
            notes.append("The number of frames changed, so the mask was reset.")
        self.session.info_changed.emit()        # frame counts; recalculates
        if notes:
            self._tell("Update", "\n".join(notes))

    # ---- time and zoom -------------------------------------------------------------------------
    def on_time(self, t: float):
        g = self.session.behav
        if g is None:
            return
        self.timeline.setPos(self.session.frame_time(t))
        a, b = zoom_window(self.session.zoom, t, "pan")
        self.session.set_zoom(a, b)

    def _clicked(self, event):
        if event.button() != Qt.LeftButton or self.session.behav is None:
            return
        pos = event.scenePos()
        if self.vb.sceneBoundingRect().contains(pos):
            self.session.set_time(float(self.vb.mapSceneToView(pos).x()))

    def _zoom(self, action):
        a, b = self.vb.viewRange()[0]
        self.session.set_zoom(*zoom_window((a, b), self.session.current_time, action))

    def _data_range(self):
        g = self.session.behav
        t = g.t[np.isfinite(g.t)] if g is not None else np.zeros(0)
        return (min(0.0, float(t[0])), float(t[-1])) if t.size > 1 else None

    def full_view(self):
        g = self.session.behav
        if g is None:
            return
        t = g.t[np.isfinite(g.t)]
        if t.size > 1:
            self.session.set_zoom(float(t[0]), float(t[-1]))
        self.vb.enableAutoRange(axis="y")

    def on_zoom(self, a, b):
        g = self.session.behav
        if g is None:
            return
        t = g.t[np.isfinite(g.t)]
        if t.size < 2:
            return
        a, b = max(a, min(0.0, t[0])), min(b, t[-1])
        if b <= a:
            return
        self._setting_range = True
        self.vb.setXRange(a, b, padding=0)
        self._setting_range = False

    def _range_changed(self, _vb, rng):
        if not self._setting_range:
            self.session.set_zoom(*rng)

    def cleanup(self):
        for sig, fn in self._connections:
            sig.disconnect(fn)
        s = self.session
        s.behav = None
        s.behav_changed.emit()          # other viewers remove their event markers
        s.info_changed.emit()
