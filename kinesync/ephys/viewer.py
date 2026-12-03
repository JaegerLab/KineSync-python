"""Ephys window: one channel of one data type (Raw, Processed 1, ...), a
digital channel on the right axis, behavior events, the shared time line and
zoom; Preprocess, Synchronize, channel map, Save and Open."""
from __future__ import annotations

import os

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel,
                               QListWidget, QMessageBox, QProgressDialog, QPushButton, QVBoxLayout,
                               QWidget)

from .. import h5io, styles
from ..timing import zoom_window
from ..widgets import ask_save_range, choose, nav_buttons, same_file
from ..windows import ModuleWindow
from .files import file_contents, open_ephys, save_ephys
from .intan import EphysReadError, read_intan
from .open_folder import read_folder
from .recording import read_channel_map, ttl_stats


def digital_trace(rise, fall, t_end):
    """Step trace (x, y) of a digital channel from its edge times: 0 before
    the first rise (1 if a fall comes first)."""
    times = np.concatenate([rise, fall])
    if times.size == 0:
        return np.array([np.nan]), np.array([np.nan])
    state = np.concatenate([np.ones(len(rise)), np.zeros(len(fall))])
    order = np.argsort(times, kind="stable")
    times, state = times[order], state[order]
    before = np.concatenate([[1 - state[0]], state[:-1]])
    x = np.concatenate([[min(0.0, times[0])], np.repeat(times, 2), [max(t_end, times[-1])]])
    y = np.concatenate([[before[0]], np.column_stack([before, state]).ravel(), [state[-1]]])
    return x, y


class EphysViewer(ModuleWindow):
    module = "ephys"
    default_size = (1100, 560)

    def __init__(self):
        super().__init__()
        s = self.session
        self.setWindowTitle("KineSync Ephys")
        self.sync_dialog = None
        self.prep_dialog = None
        self._setting_range = False
        # choose(labels, prompt, multiple) -> indices; a list dialog by default
        self.chooser = lambda labels, prompt, multiple: choose(self, labels, prompt, multiple)
        self.build_menus([("Open File…", self.open_files, "Ctrl+O"),
                          ("Open folder…", self.open_folder, None),
                          ("Save…", self.save_ephys, "Ctrl+S")])

        central = QWidget()
        grid = QGridLayout(central)
        self.setCentralWidget(central)

        # row 0: info, Synchronize, digital channel, time, type, delete; Preprocess on the right
        row = QHBoxLayout()
        self.info = QLabel("No ephys data")
        row.addWidget(self.info, 1)
        self.sync_btn = QPushButton("Synchronize")
        self.sync_btn.clicked.connect(self.open_sync)
        row.addWidget(self.sync_btn)
        self.digital_box = QComboBox()
        self.digital_box.setMinimumWidth(240)
        self.digital_box.currentIndexChanged.connect(self.draw_digital)
        row.addWidget(self.digital_box)
        self.time_box = QDoubleSpinBox(decimals=3, maximum=1e9, minimum=-1e9, suffix=" s")
        self.time_box.setPrefix("time: ")
        self.time_box.setKeyboardTracking(False)
        self.time_box.setFixedWidth(130)
        self.time_box.valueChanged.connect(self._time_typed)
        row.addWidget(self.time_box)
        self.type_box = QComboBox()
        self.type_box.setMinimumWidth(110)
        self.type_box.setPlaceholderText("no data")
        self.type_box.currentTextChanged.connect(self._type_selected)
        row.addWidget(self.type_box)
        self.delete_btn = QPushButton("✕")
        self.delete_btn.setFixedWidth(30)
        self.delete_btn.setToolTip("Delete the selected data type")
        self.delete_btn.clicked.connect(self.delete_type)
        row.addWidget(self.delete_btn)
        grid.addLayout(row, 0, 0)
        b = QPushButton("Preprocess")
        b.clicked.connect(self.open_prep)
        grid.addWidget(b, 0, 1)

        # plot: data on the left axis, digital on the right axis
        pg.setConfigOptions(antialias=False)
        self.plot = pg.PlotWidget(background="w")
        self.plot.setMenuEnabled(False)
        p = self.plot.getPlotItem()
        p.setLabel("bottom", "Time (s)")
        p.setLabel("left", "Ephys")
        self.vb = p.getViewBox()
        self.vb.setMouseMode(pg.ViewBox.PanMode)
        self.timeline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(styles.TIMELINE, width=1))
        self.timeline.setZValue(-10)
        self.timeline.setVisible(False)
        p.addItem(self.timeline, ignoreBounds=True)
        self.curve = p.plot(pen=pg.mkPen(styles.RAW, width=1))
        self.temp_curve = p.plot(pen=pg.mkPen(styles.ORANGE, width=1))
        for c in (self.curve, self.temp_curve):
            c.setDownsampling(auto=True, method="peak")
            c.setClipToView(True)
        self.event_marker = pg.ScatterPlotItem(symbol="o", size=10, brush=None,
                                               pen=pg.mkPen(styles.EVENT, width=styles.EVENT_WIDTH))
        p.addItem(self.event_marker)

        self.vb2 = pg.ViewBox(enableMenu=False)
        p.showAxis("right")
        p.scene().addItem(self.vb2)
        ax = p.getAxis("right")
        ax.linkToView(self.vb2)
        ax.setPen(pg.mkPen(styles.DIGITAL))
        ax.setTextPen(pg.mkPen(styles.DIGITAL))
        self.vb2.setXLink(self.vb)
        self.vb2.setYRange(-0.1, 1.1, padding=0)
        self.vb2.setMouseEnabled(x=False, y=False)
        self.digital_curve = pg.PlotDataItem(pen=pg.mkPen(styles.DIGITAL, width=1))
        self.vb2.addItem(self.digital_curve)
        self.vb.sigResized.connect(lambda: self.vb2.setGeometry(self.vb.sceneBoundingRect()))
        ax.setVisible(False)

        self.vb.sigXRangeChanged.connect(self._range_changed)
        self.plot.scene().sigMouseClicked.connect(self._clicked)
        grid.addWidget(self.plot, 1, 0, 2, 1)

        # right: channels, sort, zoom
        side = QVBoxLayout()
        self.chan_list = QListWidget()
        self.chan_list.currentRowChanged.connect(self._channel_selected)
        side.addWidget(self.chan_list, 1)
        sort_row = QHBoxLayout()
        b = QPushButton("Load Channel Map")
        b.clicked.connect(self.load_channel_map)
        sort_row.addWidget(b)
        # "Sort by:" (data "") keeps the analog channel order; other items
        # sort by that channel map column
        self.sort_box = QComboBox()
        self.sort_box.addItem("Sort by:", "")
        self.sort_box.setEnabled(False)
        self.sort_box.currentIndexChanged.connect(self._sort_changed)
        sort_row.addWidget(self.sort_box, 1)
        side.addLayout(sort_row)
        side.addLayout(nav_buttons(self, self.plot, "ephys", self._zoom, self.full_view, self._data_range))
        grid.addLayout(side, 1, 1, 2, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnMinimumWidth(1, 210)

        self._connections = [(s.time_changed, self.on_time), (s.zoom_changed, self.on_zoom),
                             (s.ephys_changed, self.on_ephys), (s.info_changed, self.update_info),
                             (s.windows_changed, self.update_sync_enable),
                             (s.pose_changed, self.update_sync_enable),
                             (s.behav_changed, self.draw_events)]
        for sig, fn in self._connections:
            sig.connect(fn)
        self.on_ephys()
        self.update_sync_enable()

    def sub_windows(self):
        return [w for w in (self.prep_dialog, self.sync_dialog) if w is not None]

    def has_data(self) -> bool:
        return self.session.has("ephys") or (self.session.ephys is not None and self.session.is_synced())

    # ---- open ---------------------------------------------------------------------
    def open_folder(self, folder: str | None = None):
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "Ephys recording folder (Intan or Open Ephys)",
                                                      self.session.default_path)
        if not folder:
            return
        self.session.remember_path(folder)
        self._load(lambda progress: read_folder(folder, choose=self.chooser, progress=progress))

    def open_files(self, files: list[str] | None = None):
        """Intan .rhd/.rhs file(s), or one KineSync ephys .h5 file."""
        if not files:
            files, _ = QFileDialog.getOpenFileNames(
                self, "Open ephys file(s)", self.session.default_path,
                "Intan or KineSync ephys (*.rhd *.rhs *.h5);;Intan files (*.rhd *.rhs);;KineSync ephys (*.h5)")
        if not files:
            return
        h5 = [f for f in files if f.lower().endswith(".h5")]
        if h5:
            if len(files) > 1:
                QMessageBox.warning(self, "Open File", "Select a single .h5 file, or one or more Intan files.")
                return
            self.open_h5(h5[0])
            return
        self.session.remember_path(files[0])
        self._load(lambda progress: read_intan(sorted(files), progress=progress))

    def _load(self, read):
        """read(progress) -> Recording. The progress bar and busy cursor appear
        only once reading starts, not while a reader asks to choose recordings."""
        state = {"bar": None}

        def progress(fraction, text):
            if state["bar"] is None:
                bar = QProgressDialog("Reading…", None, 0, 100, self)
                bar.setWindowTitle("Open ephys")
                bar.setMinimumDuration(300)
                bar.setWindowModality(Qt.WindowModal)
                state["bar"] = bar
                QApplication.setOverrideCursor(Qt.WaitCursor)
            state["bar"].setValue(int(100 * fraction))
            state["bar"].setLabelText(text)
            QApplication.processEvents()

        try:
            recording = read(progress)
        except EphysReadError as e:
            if str(e) != "cancelled":
                QMessageBox.warning(self, "Open", str(e))
            return
        finally:
            if state["bar"] is not None:
                QApplication.restoreOverrideCursor()
                state["bar"].close()
        self._replace(recording, None)

    def open_h5(self, filename: str, names: list[str] | None = None):
        try:
            contents = file_contents(filename)
        except (h5io.FileFormatError, OSError) as e:
            QMessageBox.warning(self, "Open File", str(e))
            return
        if not contents:
            QMessageBox.warning(self, "Open File", "The file contains no ephys data.")
            return
        if names is None:
            sel = choose(self, [f"{label} ({mb:.1f} MB)" for _, label, mb in contents], "Data to load:", True)
            if not sel:
                return
            names = [contents[k][0] for k in sel]
        self.session.remember_path(filename)
        rec, sync = open_ephys(filename, names)
        self._replace(rec, sync)

    def _replace(self, rec, sync):
        if self.prep_dialog is not None:
            self.prep_dialog.close()
        if self.sync_dialog is not None:
            self.sync_dialog.close()
        self.session.set_ephys(rec, sync)
        self.full_view()

    # ---- save ------------------------------------------------------------------------
    def save_ephys(self, filename: str | None = None, labels: list[str] | None = None, time_range="ask"):
        rec = self.session.ephys
        if rec is None or not rec.has_data():
            QMessageBox.warning(self, "Save", "There is no ephys data to save.")
            return
        types = rec.types()
        if labels is None:
            labels = types
            if len(types) > 1:
                sel = choose(self, types, "Data to save:", True)
                if not sel:
                    return
                labels = [types[k] for k in sel]
        if time_range == "ask":
            ok, time_range = ask_save_range(self, "Ephys")
            if not ok:
                return
        if filename is None:
            base = os.path.splitext(os.path.basename(rec.display_name.rstrip("\\/")))[0]
            filename, _ = QFileDialog.getSaveFileName(
                self, "Save Ephys", os.path.join(self.session.default_path, base + "_KineSync.h5"),
                "KineSync ephys (*.h5)")
            if not filename:
                return
        if any(same_file(filename, f) for f in list(rec.files) + [rec.source_file]):
            QMessageBox.warning(self, "Save refused", "That is a file this ephys data was opened from. "
                                                      "Choose another name.")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            save_ephys(filename, rec, self.session.sync, labels, time_range)
        finally:
            QApplication.restoreOverrideCursor()
        self.session.remember_path(filename)
        rec.display_name = filename
        self.update_info()

    # ---- data types ----------------------------------------------------------------------
    def _type_selected(self, label: str):
        rec = self.session.ephys
        if rec is None or not label or label == rec.selected_type:
            return
        rec.selected_type = label
        rec.temp = None            # a preview belongs to the type it was made from
        self.session.ephys_changed.emit()

    def delete_type(self):
        rec = self.session.ephys
        if rec is None:
            return
        label = rec.selected_type
        if label not in rec.types():
            return
        msg = ("Delete the raw ephys data? Only opening the recording again brings it back."
               if label == "Raw" else f"Delete {label}?")
        if QMessageBox.question(self, "Delete", msg) != QMessageBox.Yes:
            return
        i = rec.types().index(label)
        rec.delete_type(label)
        types = rec.types()
        if types:
            rec.selected_type = types[min(i, len(types) - 1)]
        self.session.ephys_changed.emit()
        self.session.info_changed.emit()

    # ---- channels and channel map ------------------------------------------------------------
    def _channel_order(self):
        rec = self.session.ephys
        return rec.channel_order() if rec is not None else []

    def _channel_selected(self, row: int):
        rec = self.session.ephys
        order = self._channel_order()
        if rec is None or not (0 <= row < len(order)):
            return
        if order[row] != rec.selected_channel:
            rec.selected_channel = order[row]
            rec.temp = None
            self.session.ephys_changed.emit()

    def _fill_channels(self):
        rec = self.session.ephys
        self.chan_list.blockSignals(True)
        self.chan_list.clear()
        if rec is not None:
            labels = rec.channel_labels()
            order = rec.channel_order()
            self.chan_list.addItems([labels[i] for i in order])
            if rec.selected_channel in order:
                self.chan_list.setCurrentRow(order.index(rec.selected_channel))
            self.chan_list.setEnabled(rec.has_data())
        self.chan_list.blockSignals(False)
        self.sort_box.blockSignals(True)
        self.sort_box.clear()
        self.sort_box.addItem("Sort by:", "")
        if rec is not None and rec.channel_map:
            for column in rec.channel_map["columns"]:
                self.sort_box.addItem(column, column)
            self.sort_box.setCurrentIndex(max(0, self.sort_box.findData(rec.sort_by)))
            self.sort_box.setEnabled(True)
        else:
            self.sort_box.setEnabled(False)
        self.sort_box.blockSignals(False)

    def load_channel_map(self, filename: str | None = None):
        rec = self.session.ephys
        if rec is None:
            return
        if not filename:
            filename, _ = QFileDialog.getOpenFileName(self, "Select Channel Mapping File",
                                                      self.session.default_path, "CSV (*.csv)")
        if not filename:
            return
        self.session.remember_path(filename)
        try:
            rec.channel_map = read_channel_map(filename, len(rec.channel_names))
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Load Channel Map", str(e))
            return
        rec.sort_by = ""
        self._fill_channels()

    def _sort_changed(self, index: int):
        rec = self.session.ephys
        if rec is not None and index >= 0:
            rec.sort_by = self.sort_box.itemData(index) or ""
            self._fill_channels()

    # ---- data changed ---------------------------------------------------------------------------
    def on_ephys(self):
        rec = self.session.ephys
        self.type_box.blockSignals(True)
        self.type_box.clear()
        if rec is not None and rec.has_data():
            self.type_box.addItems(rec.types())
            rec.current_source()          # repairs a selection that no longer exists
            self.type_box.setCurrentText(rec.selected_type)
        self.type_box.blockSignals(False)
        self.delete_btn.setEnabled(rec is not None and rec.has_data() and self.prep_dialog is None)
        self._fill_channels()

        digital = rec.digital if rec is not None else []
        labels = [ttl_stats(c)[0] for c in digital]
        old = [self.digital_box.itemText(i) for i in range(1, self.digital_box.count())]
        if labels != old:           # another recording: nothing shown
            self.digital_box.blockSignals(True)
            self.digital_box.clear()
            if not digital:
                self.digital_box.addItem("No digital channel" if rec else "No data")
            else:
                self.digital_box.addItem("Digital channel:")
                self.digital_box.addItems(labels)
            self.digital_box.setEnabled(bool(digital))
            self.digital_box.blockSignals(False)

        if rec is not None:
            self.setWindowTitle(f"KineSync Ephys: {rec.display_name}")
            self.plot.getPlotItem().setLabel("left", f"Ephys ({rec.units})")
        self.draw_data()
        self.draw_digital()
        self.update_info()

    def update_info(self, *_):
        self.update_sync_enable()
        rec, s = self.session.ephys, self.session
        if rec is None:
            self.info.setText("No ephys data")
            return
        if s.is_synced():
            y = s.sync
            rate = 1 / np.median(np.diff(y.sync_video_time))
            sync = f"Synchronized: {y.digital_channel_name} {y.edge}, {y.video_anchor.size} anchors, {rate:.4g} Hz"
        else:
            sync = "Not synchronized."
        src = rec.current_source()
        if src is None:
            self.info.setText(f"No ephys data.\n{sync}")
        else:
            self.info.setText(f"Rate: {src.sample_rate:g} Hz, Length: {src.duration:.2f} s\n{sync}")
        self.on_time(s.current_time)

    def draw_data(self, *_):
        rec = self.session.ephys
        src = rec.current_source() if rec is not None else None
        if src is None:
            self.curve.setData([], [])
            self.temp_curve.setData([], [])
            self.timeline.setVisible(False)
            self.draw_events()
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            ch = min(rec.selected_channel, src.n_channels - 1)
            self.curve.setData(np.asarray(src.t), src.channel(ch), connect="finite")
            self.curve.setPen(pg.mkPen(styles.RAW if src.label == "Raw" else styles.PROCESSED, width=1))
            if rec.temp is not None:
                self.temp_curve.setData(rec.temp["t"], rec.temp["data"], connect="finite")
            else:
                self.temp_curve.setData([], [])
        finally:
            QApplication.restoreOverrideCursor()
        self.timeline.setVisible(True)
        self.draw_events()
        self.on_time(self.session.current_time)

    def draw_events(self, *_):
        rec = self.session.ephys
        ev = self.session.current_events()
        src = rec.current_source() if rec is not None else None
        if src is None or ev is None or not len(ev["t"]):
            self.event_marker.setData([], [])
            return
        y = np.interp(ev["t"], np.asarray(src.t), src.channel(min(rec.selected_channel, src.n_channels - 1)),
                      left=np.nan, right=np.nan)
        self.event_marker.setData(ev["t"], y)

    def draw_digital(self, *_):
        rec = self.session.ephys
        k = self.digital_box.currentIndex() - 1
        axis = self.plot.getPlotItem().getAxis("right")
        if rec is None or k < 0 or k >= len(rec.digital):
            self.digital_curve.setData([], [])
            axis.setVisible(False)
            return
        ch = rec.digital[k]
        x, y = digital_trace(ch.rise, ch.fall, rec.duration)
        self.digital_curve.setData(x, y)
        axis.setVisible(True)
        axis.setLabel(ch.name)

    # ---- tool windows -----------------------------------------------------------------------------
    def update_sync_enable(self, *_):
        s = self.session
        has_frames = bool(s.frame_counts())
        has_digital = s.ephys is not None and bool(s.ephys.digital)
        self.sync_btn.setEnabled(has_frames and has_digital)
        if not has_digital:
            self.sync_btn.setToolTip("Needs ephys data with digital channels.")
        elif not has_frames:
            self.sync_btn.setToolTip("Needs Video, Pose or Behavior data.")
        else:
            self.sync_btn.setToolTip("Synchronize Video/Pose/Behavior frames to ephys time.")

    def open_sync(self):
        from .sync_dialog import SyncDialog
        if self.sync_dialog is None:
            self.sync_dialog = SyncDialog(self, selected=self.digital_box.currentIndex() - 1)
            self.sync_dialog.finished.connect(self._sync_closed)
            self.sync_dialog.show()
            self.session.windows_changed.emit()
        self.sync_dialog.raise_()
        self.sync_dialog.activateWindow()

    def _sync_closed(self, *_):
        self.sync_dialog = None
        self.session.windows_changed.emit()

    def open_prep(self):
        from .prep_dialog import PrepDialog
        if self.session.ephys is None or not self.session.ephys.has_data():
            return
        if self.prep_dialog is None:
            self.prep_dialog = PrepDialog(self)
            self.prep_dialog.finished.connect(self._prep_closed)
            self.prep_dialog.show()
            self.delete_btn.setEnabled(False)       # no deleting while it is open
            self.session.windows_changed.emit()
        self.prep_dialog.raise_()
        self.prep_dialog.activateWindow()

    def _prep_closed(self, *_):
        self.prep_dialog = None
        rec = self.session.ephys
        if rec is not None:
            rec.temp = None
        self.session.ephys_changed.emit()
        self.session.windows_changed.emit()

    # ---- time and zoom ----------------------------------------------------------------------------
    def on_time(self, t: float):
        if self.session.ephys is None:
            return
        cursor = self.session.frame_time(t)
        self.timeline.setPos(cursor)
        self.time_box.blockSignals(True)
        self.time_box.setValue(cursor)
        self.time_box.blockSignals(False)
        a, b = zoom_window(self.session.zoom, t, "pan")
        self.session.set_zoom(a, b)

    def _time_typed(self, value: float):
        self.session.set_time(value)
        self.on_time(self.session.current_time)   # show the frame time it snapped to

    def _clicked(self, event):
        if event.button() != Qt.LeftButton or self.session.ephys is None:
            return
        pos = event.scenePos()
        if not self.vb.sceneBoundingRect().contains(pos):
            return
        self.session.set_time(float(self.vb.mapSceneToView(pos).x()))

    def _zoom(self, action):
        a, b = self.vb.viewRange()[0]
        self.session.set_zoom(*zoom_window((a, b), self.session.current_time, action))

    def _data_range(self):
        rec = self.session.ephys
        src = rec.current_source() if rec is not None else None
        return (min(0.0, float(src.t[0])), src.duration) if src is not None and len(src.t) else None

    def full_view(self):
        rec = self.session.ephys
        src = rec.current_source() if rec is not None else None
        if src is None:
            return
        self.session.set_zoom(min(0.0, float(src.t[0])), src.duration)
        self.vb.enableAutoRange(axis="y")

    def on_zoom(self, a: float, b: float):
        rec = self.session.ephys
        src = rec.current_source() if rec is not None else None
        if src is None:
            return
        a, b = max(a, min(0.0, float(src.t[0]))), min(b, src.duration)
        if b <= a:
            return
        self._setting_range = True
        self.vb.setXRange(a, b, padding=0)
        self._setting_range = False

    def _range_changed(self, _vb, rng):
        if not self._setting_range:      # panned or zoomed with the mouse
            self.session.set_zoom(*rng)

    def cleanup(self):
        for sig, fn in self._connections:
            sig.disconnect(fn)
        s = self.session
        s.ephys = None
        s.sync = None
        s.info_changed.emit()
        s.ephys_changed.emit()
