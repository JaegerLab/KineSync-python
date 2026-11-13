"""Pose window: x / y traces (and likelihood) of one body part on the shared
timeline, with the Pose Fix overlay and its click edits."""
from __future__ import annotations

import os

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import (QApplication, QCheckBox, QFileDialog, QGridLayout, QHBoxLayout,
                               QLabel, QListWidget, QMessageBox, QPushButton,
                               QSpinBox, QVBoxLayout, QWidget)

from .. import styles
from ..timing import time_to_frame, zoom_window
from ..widgets import FrameRateField, ask_save_range, nav_buttons, same_file
from ..windows import ModuleWindow
from .data import PoseReadError, align_frames, read_pose, save_csv
from .fix import BAD, GOOD, QUEST, REJECT, SEED, UNFLAG, pose_fix, toggle_jump


def _symbol_item(name):
    label, symbol, color, filled = styles.FIX_LAYERS[name]
    item = pg.PlotDataItem(pen=None, symbol=symbol, symbolSize=styles.MARK_SIZE,
                           symbolPen=pg.mkPen(color, width=1.5),
                           symbolBrush=pg.mkBrush(color) if filled else None, name=label)
    item.setClipToView(True)
    return item


def _attn_item(name):
    label, color = styles.ATTN_LAYERS[name]
    return pg.PlotDataItem(pen=None, symbol="t", symbolSize=styles.ATTN_SIZE,
                           symbolPen=pg.mkPen(color, width=1.5), symbolBrush=None, name=label)


class PoseViewer(ModuleWindow):
    module = "pose"
    default_size = (1100, 560)

    def __init__(self):
        super().__init__()
        s = self.session
        self.setWindowTitle("KineSync Pose")
        self.t = np.zeros(0)
        self.fix_dialog = None
        self._setting_range = False
        self.build_menus([("Open…", self.open_pose, "Ctrl+O"), ("Save…", self.save_pose, "Ctrl+S")])

        central = QWidget()
        grid = QGridLayout(central)
        self.setCentralWidget(central)

        # row 0: info, X Y P, frame rate, frame, Pose Fix
        row = QHBoxLayout()
        self.info = QLabel("No pose data")
        row.addWidget(self.info, 1)
        self.chk = {}
        for key, on in (("x", True), ("y", True), ("p", False)):
            c = QCheckBox(key.upper())
            c.setChecked(on)
            c.toggled.connect(self.redraw)
            row.addWidget(c)
            self.chk[key] = c
        row.addWidget(FrameRateField())
        self.frame_box = QSpinBox(maximum=0)
        self.frame_box.setPrefix("frame: ")
        self.frame_box.setKeyboardTracking(False)
        self.frame_box.setFixedWidth(110)
        self.frame_box.valueChanged.connect(self._frame_typed)
        row.addWidget(self.frame_box)
        grid.addLayout(row, 0, 0)
        fix_btn = QPushButton("Pose Fix")
        fix_btn.clicked.connect(self.open_fix)
        grid.addWidget(fix_btn, 0, 1)

        # plot: x, y on the left axis (pixels, downwards), likelihood on the right
        self.plot = pg.PlotWidget(background="w")
        self.plot.setMenuEnabled(False)
        p = self.plot.getPlotItem()
        p.setLabel("bottom", "Time (s)")
        p.setLabel("left", "Location (pixel)")
        self.vb = p.getViewBox()
        self.vb.invertY(True)
        self.vb.setMouseMode(pg.ViewBox.PanMode)
        self.legend = p.addLegend(offset=(-10, -10), labelTextColor=(40, 40, 40),
                                  brush=pg.mkBrush(255, 255, 255, 200))

        self.timeline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(styles.TIMELINE))
        self.timeline.setZValue(-10)
        p.addItem(self.timeline, ignoreBounds=True)

        # fix overlay, per coordinate: interpolation behind the trace, then
        # the trace, jumps, segment labels, attention signs
        self.layers = {"x": {}, "y": {}}
        for c in ("x", "y"):
            L = self.layers[c]
            L["interp"] = pg.PlotDataItem(pen=pg.mkPen(styles.INTERP, width=2, style=Qt.DotLine),
                                          connect="finite", name="Interpolation")
            L["interp"].setDownsampling(auto=True, method="peak")
            L["interp"].setClipToView(True)
            p.addItem(L["interp"])
        self.curves = {}
        for c, color in (("x", styles.X_COLOR), ("y", styles.Y_COLOR)):
            cv = p.plot(pen=pg.mkPen(color, width=1), name=c.upper())
            cv.setDownsampling(auto=True, method="peak")
            cv.setClipToView(True)
            self.curves[c] = cv
        for c in ("x", "y"):
            L = self.layers[c]
            L["jump"] = pg.PlotDataItem(pen=pg.mkPen(styles.JUMP, width=1, style=Qt.DashLine),
                                        connect="pairs", name="Jump")
            p.addItem(L["jump"])
            for name in styles.FIX_LAYERS:
                L[name] = _symbol_item(name)
                p.addItem(L[name])
            for name in styles.ATTN_LAYERS:
                L[name] = _attn_item(name)
                p.addItem(L[name])
        # behavior events on the x and y traces
        self.events = {}
        for c in ("x", "y"):
            self.events[c] = pg.ScatterPlotItem(symbol="o", size=10, brush=None,
                                                pen=pg.mkPen(styles.EVENT, width=styles.EVENT_WIDTH))
            p.addItem(self.events[c])

        self.vb2 = pg.ViewBox(enableMenu=False)
        p.showAxis("right")
        p.scene().addItem(self.vb2)
        ax = p.getAxis("right")
        ax.linkToView(self.vb2)
        ax.setPen(pg.mkPen(styles.P_COLOR))
        ax.setTextPen(pg.mkPen(styles.P_COLOR))
        ax.setLabel("Likelihood")
        self.vb2.setXLink(self.vb)
        self.vb2.setYRange(0, 1, padding=0.02)
        self.vb2.setMouseEnabled(x=False, y=False)
        self.p_curve = pg.PlotDataItem(pen=pg.mkPen(styles.P_COLOR, width=1))
        self.p_curve.setDownsampling(auto=True, method="peak")
        self.p_curve.setClipToView(True)
        self.vb2.addItem(self.p_curve)
        self.vb.sigResized.connect(lambda: self.vb2.setGeometry(self.vb.sceneBoundingRect()))

        self.vb.sigXRangeChanged.connect(self._range_changed)
        self.plot.scene().sigMouseClicked.connect(self._clicked)
        grid.addWidget(self.plot, 1, 0, 2, 1)

        # right: body parts, delete, zoom
        side = QVBoxLayout()
        self.part_list = QListWidget()
        self.part_list.currentTextChanged.connect(self._part_selected)
        side.addWidget(self.part_list, 1)
        self.delete_btn = QPushButton("Delete bodypart")
        self.delete_btn.clicked.connect(self.delete_part)
        side.addWidget(self.delete_btn)
        side.addLayout(nav_buttons(self, self.plot, "pose", self._zoom, self.full_view, self._data_range))
        grid.addLayout(side, 1, 1, 2, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnMinimumWidth(1, 210)

        self._connections = [(s.time_changed, self.on_time), (s.zoom_changed, self.on_zoom),
                             (s.pose_changed, self.on_pose), (s.info_changed, self.on_info),
                             (s.behav_changed, self.draw_events)]
        for sig, fn in self._connections:
            sig.connect(fn)
        if s.pose is not None:
            self.on_pose("open")
            self.on_info()

    def sub_windows(self):
        return [self.fix_dialog] if self.fix_dialog is not None else []

    def draw_events(self, *_):
        ev = self.session.current_events()
        for i, c in enumerate(("x", "y")):
            if ev is None or self.session.pose is None or not self.chk[c].isChecked():
                self.events[c].setData([], [])
            else:
                self.events[c].setData(ev["t"], ev[c])

    # ---- open / save --------------------------------------------------------------
    def open_pose(self, filename: str | None = None, quiet: bool = False):
        if not filename:
            filename, _ = QFileDialog.getOpenFileName(
                self, "Open pose file", self.session.default_path,
                "Pose files (*.csv *.h5 *.mat);;DeepLabCut csv (*.csv);;DeepLabCut h5 (*.h5);;"
                "MAT-files (*.mat)")
        if not filename:
            return
        self.session.remember_path(filename)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            pose = read_pose(filename)
            n_video = self.session.video.n_frames if self.session.video is not None else None
            first, last = (int(pose.frame_index.min()), int(pose.frame_index.max())) \
                if pose.n_frames else (0, -1)
            how = align_frames(pose, n_video)
        except (PoseReadError, OSError, ValueError) as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Open pose", f"Cannot open {filename}:\n{e}")
            return
        QApplication.restoreOverrideCursor()
        if self.fix_dialog is not None:
            self.fix_dialog.close()
        span = f"frames {first} to {last}"
        if how == "shifted" and not quiet:
            QMessageBox.information(self, "Cropped pose file",
                                    f"The pose file holds {span}. The open video has the same number of "
                                    f"frames, so they are shown as frames 0 to {pose.n_frames - 1}.")
        elif how == "padded" and not quiet:
            if n_video is None:
                note = "No video is open: frames before and between them are empty."
            elif n_video < pose.n_frames:
                note = f"The open video has only {n_video} frames."
            else:
                note = f"Missing frames are empty, up to the video length ({n_video})."
            QMessageBox.information(self, "Cropped pose file", f"The pose file holds {span}. {note}")
        self.session.set_pose(pose)
        self.full_view()

    def save_pose(self, filename: str | None = None, time_range="ask"):
        pose = self.session.pose
        if pose is None:
            QMessageBox.warning(self, "Save", "There is no pose data to save.")
            return
        if time_range == "ask":
            ok, time_range = ask_save_range(self, "Pose")
            if not ok:
                return
        rows = None
        if time_range:
            rows = (self.t >= time_range[0]) & (self.t <= time_range[1])
            if not rows.any():
                QMessageBox.warning(self, "Save", "No frames lie in the zoom window.")
                return
        if filename is None:
            base = os.path.splitext(os.path.basename(pose.source_file))[0]
            folder = self.session.default_path or os.path.dirname(pose.source_file)
            filename, _ = QFileDialog.getSaveFileName(self, "Save pose",
                                                      os.path.join(folder, base + "_KineSync.csv"),
                                                      "DeepLabCut csv (*.csv)")
            if not filename:
                return
        if same_file(filename, pose.source_file):
            QMessageBox.warning(self, "Save refused", "That is the file this pose data was opened from. "
                                                      "Choose another name.")
            return
        try:
            save_csv(filename, pose, rows)
        except (PoseReadError, OSError) as e:
            QMessageBox.warning(self, "Save", str(e))
            return
        self.session.remember_path(filename)
        pose.filename = filename
        self.setWindowTitle(f"KineSync Pose: {filename}")

    # ---- body parts ------------------------------------------------------------------
    def _part_selected(self, name: str):
        pose = self.session.pose
        if pose is not None and name and name != pose.selected:
            pose.selected = name
            self.session.pose_changed.emit("selection")

    def delete_part(self):
        pose = self.session.pose
        if pose is None:
            return
        part = pose.selected
        if len(pose.bodyparts) < 2:
            QMessageBox.warning(self, "Delete bodypart", "The only body part cannot be deleted.")
            return
        if QMessageBox.question(self, "Delete bodypart", f"Delete {part}?") != QMessageBox.Yes:
            return
        pose.delete(part)
        self.session.pose_changed.emit("delete")

    def open_fix(self):
        if self.session.pose is None:
            return
        from .fix_dialog import PoseFixDialog
        if self.fix_dialog is None:
            self.fix_dialog = PoseFixDialog(self)
            self.fix_dialog.finished.connect(self._fix_closed)
            self.fix_dialog.show()
            self.session.windows_changed.emit()
        self.fix_dialog.raise_()
        self.fix_dialog.activateWindow()

    def _fix_closed(self, *_):
        self.fix_dialog = None
        self.session.windows_changed.emit()

    # ---- data changed -------------------------------------------------------------
    def on_pose(self, kind: str):
        pose = self.session.pose
        if kind in ("open", "commit", "delete", "close", "load"):
            self.part_list.blockSignals(True)
            self.part_list.clear()
            if pose is not None:
                self.part_list.addItems(pose.bodyparts)
            self.part_list.blockSignals(False)
        if pose is not None:
            items = self.part_list.findItems(pose.selected, Qt.MatchExactly)
            if items and self.part_list.currentItem() is not items[0]:
                self.part_list.blockSignals(True)
                self.part_list.setCurrentItem(items[0])
                self.part_list.blockSignals(False)
            self.setWindowTitle(f"KineSync Pose: {pose.filename}")
        self.delete_btn.setEnabled(pose is not None)
        if kind in ("open", "close", "load"):
            self.on_info()
        else:
            self.redraw()

    def on_info(self):
        pose = self.session.pose
        if pose is None:
            self.t = np.zeros(0)
            self.redraw()
            return
        self.t = self.session.frame_times(pose.n_frames)
        _, source = self.session.frame_rate()
        self.plot.getPlotItem().setLabel("bottom", "Frame" if source == "none" else "Time (s)")
        self.frame_box.blockSignals(True)
        self.frame_box.setRange(0, max(0, pose.n_frames - 1))
        self.frame_box.blockSignals(False)
        self.redraw()

    def redraw(self, *_):
        pose = self.session.pose
        show = {k: c.isChecked() for k, c in self.chk.items()}
        if pose is None or not pose.parts or self.t.size != pose.n_frames:
            for cv in (*self.curves.values(), self.p_curve):
                cv.setData([], [])
            self._hide_fix()
            self.info.setText("No pose data")
            self.timeline.setVisible(False)
            return
        a = pose.parts[pose.selected]
        t = self.t
        for i, c in enumerate(("x", "y")):
            self.curves[c].setData(t, a[:, i], connect="finite")
            self.curves[c].setVisible(show[c])
        self.p_curve.setData(t, a[:, 2], connect="finite")
        self.p_curve.setVisible(show["p"])
        self.plot.getPlotItem().getAxis("right").setVisible(show["p"])
        if pose.has_preview():
            self._draw_fix(pose, show)
        else:
            self._hide_fix()
        self._update_legend()
        self.draw_events()
        self.timeline.setVisible(True)
        self.on_time(self.session.current_time)

    # ---- fix overlay -------------------------------------------------------------------
    def _hide_fix(self):
        for L in self.layers.values():
            for item in L.values():
                item.setData([], [])
                item.setVisible(False)

    def _draw_fix(self, pose, show):
        seg, edit, t = pose.seg, pose.point_edit, self.t
        raw = pose.parts[pose.selected]
        fe = seg.frame_flags()
        good = fe > 0
        win = seg.seed_width
        near = ~good
        near = near | np.concatenate([near[1:], [False]]) | np.concatenate([[False], near[:-1]])
        user_good = np.repeat((seg.flag == SEED) & ~(seg.len >= win), seg.len)
        sel = {"good": fe == GOOD, "userGood": user_good, "bad": fe == BAD, "quest": fe == QUEST,
               "userBad": fe == REJECT, "unflag": fe == UNFLAG}
        jumps = seg.stop[:-1]
        conflict = seg.stop[:-1][seg.conflict]
        k = np.flatnonzero(((seg.flag == BAD) | (seg.flag == QUEST)) & (seg.len >= styles.LONG_BAD_FRAC * win))
        for i, c in enumerate(("x", "y")):
            L = self.layers[c]
            v, vfix = raw[:, i], pose.temp[:, i]
            vis = show[c]
            L["interp"].setData(t, np.where(near, vfix, np.nan), connect="finite")
            jx = np.column_stack([t[jumps], t[jumps + 1]]).ravel()
            jy = np.column_stack([v[jumps], v[jumps + 1]]).ravel()
            L["jump"].setData(jx, jy, connect="pairs")
            for name, s in sel.items():
                L[name].setData(t[s], v[s])
            add = edit.add_x if c == "x" else edit.add_y
            s = np.isfinite(add)
            L["userAdd"].setData(t[s], add[s])
            L["userRemove"].setData(t[edit.removed], v[edit.removed])
            f = np.concatenate([conflict, conflict + 1])
            L["attnConflict"].setData(t[f], v[f])
            f = np.concatenate([seg.start[k], seg.stop[k]])
            L["attnLongBad"].setData(t[f], v[f])
            d = np.diff(np.concatenate([[0], (~good & np.isfinite(vfix)).astype(int), [0]]))
            rs, re = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
            long = (re - rs + 1) >= styles.LONG_INTERP_FRAC * win
            f = np.concatenate([rs[long], re[long]])
            L["attnInterp"].setData(t[f], vfix[f])
            for name, item in L.items():
                on = vis
                if name in styles.LABEL_LAYERS:
                    on = on and pose.show_labels
                if name in styles.ATTN_LAYERS:
                    on = on and pose.show_attn
                item.setVisible(on)

    def _update_legend(self):
        self.legend.clear()
        for c in ("x", "y"):
            if self.curves[c].isVisible():
                self.legend.addItem(self.curves[c], c.upper())
        if self.p_curve.isVisible():
            self.legend.addItem(self.p_curve, "P")
        order = ["interp", "jump", *styles.FIX_LAYERS, *styles.ATTN_LAYERS]
        for name in order:
            for c in ("x", "y"):
                item = self.layers[c][name]
                x, _ = item.getData()
                if item.isVisible() and x is not None and len(x):
                    self.legend.addItem(item, item.name())
                    break

    # ---- clicks: time, and Pose Fix edits -----------------------------------------------
    def _clicked(self, event):
        pose = self.session.pose
        if event.button() != Qt.LeftButton or pose is None or self.t.size == 0:
            return
        pos = event.scenePos()
        if not self.vb.sceneBoundingRect().contains(pos):
            return
        tc = float(self.vb.mapSceneToView(pos).x())
        mods = event.modifiers()
        ctrl, shift = bool(mods & Qt.ControlModifier), bool(mods & Qt.ShiftModifier)
        if not (ctrl or shift):
            self.session.set_time(tc)
            return
        if not pose.has_preview() or not self._on_trace(pos, tc):
            return
        x, y = pose.xy(pose.selected)
        seg = pose.seg
        if ctrl:                        # add the jump here, or remove the nearest one
            seg = toggle_jump(seg, self._jump_at(tc, seg))
        else:                           # shift: confirm / reject the segment
            f = time_to_frame(self.t, tc)
            k = seg.segment_of(f)
            seg = seg.copy()
            seg.flag[k] = REJECT if seg.flag[k] > 0 else SEED
            seg.is_new[k] = True
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            _, _, _, pose.seg = pose_fix(x, y, seg=seg)    # rechecks only around the edit
            pose.refresh_preview()
        finally:
            QApplication.restoreOverrideCursor()
        self.session.pose_changed.emit("preview")

    def _on_trace(self, scene_pos, tc, tol_px=8) -> bool:
        """The click is on (near) a shown x or y trace."""
        pose = self.session.pose
        f = time_to_frame(self.t, tc)
        a = pose.parts[pose.selected]
        for i, c in enumerate(("x", "y")):
            if not self.chk[c].isChecked() or not np.isfinite(a[f, i]):
                continue
            p = self.vb.mapViewToScene(QPointF(self.t[f], a[f, i]))
            if abs(p.y() - scene_pos.y()) <= tol_px:
                return True
        # between two frames of a steep jump: near the jump line
        return any(self._near_jump_line(scene_pos, tc, i) for i in (0, 1) if self.chk["xy"[i]].isChecked())

    def _near_jump_line(self, scene_pos, tc, col, tol_px=8):
        pose = self.session.pose
        n = self.t.size
        f = int(np.clip(np.searchsorted(self.t, tc) - 1, 0, n - 2))
        v = pose.parts[pose.selected][:, col]
        if not (np.isfinite(v[f]) and np.isfinite(v[f + 1])):
            return False
        y0 = self.vb.mapViewToScene(QPointF(self.t[f], v[f])).y()
        y1 = self.vb.mapViewToScene(QPointF(self.t[f + 1], v[f + 1])).y()
        return min(y0, y1) - tol_px <= scene_pos.y() <= max(y0, y1) + tol_px

    def _jump_at(self, tc, seg) -> int:
        """Frame a: the jump lies between a and a+1. Snaps to an existing jump
        within SNAP_PX pixels."""
        t = self.t
        n = t.size
        a = int(np.clip(np.searchsorted(t, tc, side="right") - 1, 0, n - 2))
        J = seg.stop[:-1]
        if J.size:
            centers = (t[J] + t[J + 1]) / 2
            j = int(np.argmin(np.abs(centers - tc)))
            tol = styles.SNAP_PX * self.vb.viewPixelSize()[0]
            if abs(centers[j] - tc) <= tol:
                a = int(J[j])
        return a

    # ---- time and zoom --------------------------------------------------------------------
    def on_time(self, t: float):
        pose = self.session.pose
        if pose is None or self.t.size == 0:
            return
        f = time_to_frame(self.t, t)
        self.timeline.setPos(self.session.frame_time(t))
        self.frame_box.blockSignals(True)
        self.frame_box.setValue(f)
        self.frame_box.blockSignals(False)
        x, y, p = pose.parts[pose.selected][f]
        tmax = np.nanmax(self.t)
        self.info.setText(f"total frames: {pose.n_frames}, total time: {tmax:.2f}\n"
                          f"x={x:.6g}, y={y:.6g}, p={p:.3g}")
        a, b = zoom_window(self.session.zoom, t, "pan")
        self.session.set_zoom(a, b)

    def _frame_typed(self, f: int):
        if self.t.size:
            self.session.set_time(float(self.t[f]))

    def _zoom(self, action):
        a, b = self.vb.viewRange()[0]
        self.session.set_zoom(*zoom_window((a, b), self.session.current_time, action))

    def _data_range(self):
        ft = self.t[np.isfinite(self.t)]
        return (min(0.0, float(ft[0])), float(ft[-1])) if ft.size > 1 else None

    def full_view(self):
        ft = self.t[np.isfinite(self.t)]
        if ft.size > 1:
            self.session.set_zoom(float(ft[0]), float(ft[-1]))
        self.vb.enableAutoRange(axis="y")

    def on_zoom(self, a: float, b: float):
        ft = self.t[np.isfinite(self.t)]
        if ft.size < 2:
            return
        a, b = max(a, min(0.0, ft[0])), min(b, ft[-1])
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
        self.session.set_pose(None)
