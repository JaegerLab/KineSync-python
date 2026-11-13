"""Video window: shows the frame at the shared time, and moves the shared time
when you step, play, drag the slider or type a time or frame."""
from __future__ import annotations

import os

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QApplication, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout,
                               QInputDialog, QLabel, QMessageBox, QPushButton, QSlider, QSpinBox,
                               QWidget)

from .. import styles
from ..timing import time_to_frame
from ..widgets import FrameRateField, ask_save_range
from ..windows import ModuleWindow
from .export import event_alpha, write_marked_video
from .reader import VideoReader


class _VideoViewBox(pg.ViewBox):
    """Image view that lets the viewer drag pose markers and take Ctrl/Shift
    clicks; everything else pans and zooms as usual."""

    def __init__(self, viewer, **kw):
        super().__init__(**kw)
        self.viewer = viewer
        self._drag = None

    def mouseClickEvent(self, ev):
        if ev.button() == Qt.LeftButton and ev.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier):
            if self.viewer.edit_click(self.mapSceneToView(ev.scenePos()), ev.modifiers()):
                ev.accept()
                return
        super().mouseClickEvent(ev)

    def mouseDragEvent(self, ev, axis=None):
        if ev.button() == Qt.LeftButton:
            if ev.isStart():
                self._drag = self.viewer.marker_at(ev.buttonDownScenePos())
            if self._drag:
                ev.accept()
                pos = self.mapSceneToView(ev.scenePos())
                self.viewer.drag_move(self._drag, pos)
                if ev.isFinish():
                    self.viewer.drag_end(self._drag, pos)
                    self._drag = None
                return
        super().mouseDragEvent(ev, axis)


class VideoViewer(ModuleWindow):
    module = "video"
    default_size = (700, 720)

    def __init__(self):
        super().__init__()
        s = self.session
        self.setWindowTitle("KineSync Video")
        self.frame_idx = 0
        self.t = np.zeros(0)        # time of every frame (s)
        self.step = 1               # frames per < > click and per play tick
        self.exporting = False
        self.abort_export = False

        self.build_menus([("Open…", self.open_video, "Ctrl+O"), ("Save…", self.save_video, "Ctrl+S")])

        central = QWidget()
        grid = QGridLayout(central)
        self.setCentralWidget(central)

        # row 0: info, frame rate, time, frame, < >
        row = QHBoxLayout()
        self.info = QLabel("No video")
        row.addWidget(self.info, 1)
        row.addWidget(FrameRateField())
        self.time_box = QDoubleSpinBox(decimals=3, maximum=1e9, minimum=-1e9, suffix=" s")
        self.time_box.setPrefix("time: ")
        self.time_box.setKeyboardTracking(False)
        self.time_box.setFixedWidth(130)
        self.time_box.valueChanged.connect(self._time_typed)
        row.addWidget(self.time_box)
        self.frame_box = QSpinBox(maximum=0)
        self.frame_box.setPrefix("frame: ")
        self.frame_box.setKeyboardTracking(False)
        self.frame_box.setFixedWidth(110)
        self.frame_box.valueChanged.connect(self._frame_typed)
        row.addWidget(self.frame_box)
        self.prev_btn = QPushButton("<")
        self.next_btn = QPushButton(">")
        for b, d in ((self.prev_btn, -1), (self.next_btn, 1)):
            b.setFixedWidth(48)
            b.setToolTip("Ctrl+Click to change the step size")
            b.clicked.connect(lambda _=False, d=d: self._step_clicked(d))
            row.addWidget(b)
        grid.addLayout(row, 0, 0, 1, 2)

        # row 1: slider, play
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setTickPosition(QSlider.TicksBelow)
        self.slider.valueChanged.connect(self._slider_moved)
        grid.addWidget(self.slider, 1, 0)
        self.play_btn = QPushButton("Play")
        self.play_btn.setFixedWidth(100)
        self.play_btn.clicked.connect(self.toggle_play)
        grid.addWidget(self.play_btn, 1, 1)

        # row 2: image
        self.view = pg.GraphicsLayoutWidget()
        self.view.setBackground("w")
        self.vb = _VideoViewBox(self, lockAspect=True, invertY=True, enableMenu=False)
        self.view.addItem(self.vb)
        self.image = pg.ImageItem()
        self.vb.addItem(self.image)
        # pose markers: Pose Fix preview below, raw marker on top
        self.temp_marker = pg.ScatterPlotItem(symbol="o", size=8, brush=None,
                                              pen=pg.mkPen(styles.POSE_PREVIEW, width=1.5))
        self.pose_marker = pg.ScatterPlotItem(symbol="+", size=9, brush=pg.mkBrush(styles.POSE_MARKER),
                                              pen=pg.mkPen(styles.POSE_MARKER, width=1.5))
        self.event_marker = pg.ScatterPlotItem(symbol="o", size=10, brush=None)
        for z, m in ((9, self.event_marker), (10, self.temp_marker), (11, self.pose_marker)):
            m.setZValue(z)
            self.vb.addItem(m)
        self.view.scene().sigMouseMoved.connect(self._hover)
        grid.addWidget(self.view, 2, 0, 1, 2)
        grid.setRowStretch(2, 1)

        self.timer = QTimer(self, interval=20)
        self.timer.timeout.connect(self._tick)

        self._connections = [(s.time_changed, self.on_time), (s.info_changed, self.on_info),
                             (s.pose_changed, self.update_markers), (s.behav_changed, self.update_markers)]
        for sig, fn in self._connections:
            sig.connect(fn)
        if s.video is not None:          # window re-opened, or a session loaded
            self.on_info()
            self.vb.autoRange(padding=0)

    # ---- open ------------------------------------------------------------
    def open_video(self, filename: str | None = None):
        if not filename:
            filename, _ = QFileDialog.getOpenFileName(self, "Open video", self.session.default_path,
                                                      "Video (*.mp4 *.avi *.mov *.mkv);;All files (*)")
        if not filename:
            return
        self.session.remember_path(filename)
        self.timer.stop()
        self.play_btn.setText("Play")
        try:
            reader = VideoReader(filename)
        except Exception as e:     # noqa: BLE001  shown to the user
            QMessageBox.warning(self, "Open video", f"Cannot open {filename}:\n{e}")
            return
        self.frame_idx = 0
        self.session.set_video(reader)       # emits info_changed -> on_info
        self.vb.autoRange(padding=0)
        self.session.set_time(float(self.t[0]))

    # ---- shared time and time base ----------------------------------------
    def on_info(self):
        v = self.session.video
        if v is None:
            return
        self.t = self.session.frame_times(v.n_frames)
        last = self._last_frame()
        for w in (self.slider, self.frame_box):
            w.blockSignals(True)
            w.setRange(0, last)
            w.blockSignals(False)
        rate, _ = self.session.frame_rate()
        self.slider.setTickInterval(max(1, int(round(60 * rate))))   # a tick per minute
        self.info.setText(f"Size: {v.width}×{v.height} px   Frames: {v.n_frames}")
        self.setWindowTitle(f"KineSync Video: {v.filename}")
        self._show_frame(time_to_frame(self.t, self.session.current_time), force=True)

    def on_time(self, t: float):
        if self.session.video is None or self.t.size == 0:
            return
        i = time_to_frame(self.t, t)
        if self.timer.isActive() and i >= self._last_frame():
            self._stop()
        self._show_frame(i)

    def _last_frame(self) -> int:
        finite = np.flatnonzero(np.isfinite(self.t))
        return int(finite[-1]) if finite.size else 0

    def _show_frame(self, i: int, force: bool = False):
        i = int(min(max(i, 0), self._last_frame()))
        if i != self.frame_idx or force or self.image.image is None:
            self.image.setImage(self.session.video.frame(i), autoLevels=False, levels=(0, 255))
            self.frame_idx = i
        for w, value in ((self.frame_box, i), (self.slider, i), (self.time_box, float(self.t[i]))):
            w.blockSignals(True)
            w.setValue(value)
            w.blockSignals(False)
        self.update_markers()

    # ---- pose markers -------------------------------------------------------------
    def update_markers(self, *_):
        """Cyan + at the selected body part; green o at its Pose Fix preview;
        magenta event circles, fading with their time from this frame."""
        pose = self.session.pose
        f = self.frame_idx
        ev = self.session.current_events() if not self.exporting else None
        if ev is not None and len(ev["t"]) and self.t.size:
            alpha = event_alpha(ev["t"], self.t[min(f, self.t.size - 1)])
            pens = [pg.mkPen(styles.EVENT + (int(255 * a),), width=styles.EVENT_WIDTH) for a in alpha]
            self.event_marker.setData(ev["x"], ev["y"], pen=pens)
        else:
            self.event_marker.setData([], [])
        raw = tmp = None
        if self.session.video is not None and pose is not None and pose.parts and f < pose.n_frames:
            raw = pose.parts[pose.selected][f, :2]
            if pose.has_preview():
                tmp = pose.temp[f, :2]
        for marker, xy in ((self.pose_marker, raw), (self.temp_marker, tmp)):
            if xy is not None and np.all(np.isfinite(xy)):
                marker.setData([xy[0]], [xy[1]])
            else:
                marker.setData([], [])

    def marker_at(self, scene_pos, tol_px=10):
        """'raw' or 'temp' when scene_pos is on that marker, else None."""
        best, best_d = None, tol_px
        for name, marker in (("raw", self.pose_marker), ("temp", self.temp_marker)):
            x, y = marker.getData()
            if len(x) == 0:
                continue
            p = self.vb.mapViewToScene(pg.Point(float(x[0]), float(y[0])))
            d = np.hypot(p.x() - scene_pos.x(), p.y() - scene_pos.y())
            if d <= best_d:
                best, best_d = name, d
        return best

    def drag_move(self, which, pos):
        marker = self.pose_marker if which == "raw" else self.temp_marker
        marker.setData([pos.x()], [pos.y()])

    def drag_end(self, which, pos):
        pose = self.session.pose
        f = self.frame_idx
        if pose is None or f >= pose.n_frames:
            return
        if which == "raw":           # move the tracked point itself
            pose.parts[pose.selected][f, :2] = (pos.x(), pos.y())
            self.session.pose_changed.emit("edit")
        else:                        # a moved preview point is a point edit
            self.set_preview_point(f, (pos.x(), pos.y()))

    def edit_click(self, pos, modifiers) -> bool:
        """Ctrl+click adds the preview point here, Shift+click removes it.
        Only while a Pose Fix preview exists for the selected body part."""
        pose = self.session.pose
        if pose is None or not pose.has_preview() or self.frame_idx >= pose.n_frames:
            return False
        if self.image.image is None:
            return False
        h, w = self.image.image.shape[:2]
        if not (0 <= pos.x() <= w and 0 <= pos.y() <= h):
            return False
        if modifiers & Qt.ControlModifier:
            self.set_preview_point(self.frame_idx, (pos.x(), pos.y()))
        else:
            self.set_preview_point(self.frame_idx, None)
        return True

    def set_preview_point(self, frame, xy):
        pose = self.session.pose
        if not pose.has_preview():
            return
        if xy is None:
            pose.point_edit.remove(frame)
        else:
            pose.point_edit.add(frame, xy)
        pose.refresh_preview()
        self.session.pose_changed.emit("preview")

    def _hover(self, scene_pos):
        on = self.marker_at(scene_pos) is not None
        self.view.setCursor(Qt.OpenHandCursor if on else Qt.ArrowCursor)

    # ---- user input --------------------------------------------------------
    def _go_to_frame(self, i: int):
        i = int(min(max(i, 0), self._last_frame()))
        self.session.set_time(float(self.t[i]))
        self._show_frame(i)      # also when the time did not change

    def _time_typed(self, value: float):
        if self.session.video is None:
            return
        self.session.set_time(value)
        self._show_frame(self.frame_idx)   # the box shows the time of the frame it snapped to

    def _frame_typed(self, value: int):
        if self.session.video is not None:
            self._go_to_frame(value)

    def _slider_moved(self, value: int):
        if self.session.video is not None:
            self._go_to_frame(value)

    def _step_clicked(self, direction: int):
        if QApplication.keyboardModifiers() & Qt.ControlModifier:
            new = self.step * 2 if direction > 0 else self.step // 2
            if 1 <= new <= 16:
                self.step = new
                n = new.bit_length()
                self.next_btn.setText(">" * n)
                self.prev_btn.setText("<" * n)
            return
        if self.session.video is not None:
            self._go_to_frame(self.frame_idx + direction * self.step)

    def _stop(self):
        self.timer.stop()
        self.play_btn.setText("Play")

    def _tick(self):
        # advance from the frame shown, so slow drawing never skips a step
        nxt = min(self._last_frame(), self.frame_idx + self.step)
        self._go_to_frame(nxt)
        if nxt >= self._last_frame():
            self._stop()

    # ---- Save: the video with the markers drawn in ----------------------------------
    def save_video(self, filename: str | None = None, quality: int | None = None, time_range="ask"):
        v = self.session.video
        if self.exporting:
            return
        if v is None:
            QMessageBox.warning(self, "Save", "There is no video to save.")
            return
        if time_range == "ask":
            ok, time_range = ask_save_range(self, "Video")
            if not ok:
                return
        inside = np.isfinite(self.t)
        if time_range:
            inside &= (self.t >= time_range[0]) & (self.t <= time_range[1])
        if not inside.any():
            QMessageBox.warning(self, "Save", "No video frames lie in the zoom window.")
            return
        idx = np.flatnonzero(inside)
        frames = np.arange(idx[0], idx[-1] + 1)
        if filename is None:
            base = os.path.splitext(os.path.basename(v.filename))[0]
            filename, _ = QFileDialog.getSaveFileName(
                self, "Save video", os.path.join(self.session.default_path, base + "_KineSync.mp4"),
                "MPEG-4 video (*.mp4)")
            if not filename:
                return
        if os.path.normcase(os.path.abspath(filename)) == os.path.normcase(os.path.abspath(v.filename)):
            QMessageBox.warning(self, "Save refused", "That is the source video. Choose another name.")
            return
        if quality is None:
            quality, ok = QInputDialog.getInt(self, "Video quality", "Quality (0 to 100):", 80, 0, 100)
            if not ok:
                return
        pose = self.session.pose
        state = {"events": self.session.current_events(),
                 "pose": pose.xy(pose.selected) if pose is not None and pose.parts else None}
        rate, _ = self.session.frame_rate()
        self.session.remember_path(filename)
        # video pixels per screen point, so markers look as in the window now
        vr = self.vb.viewRect()
        px_per_point = max(vr.width() / max(1, self.vb.width()), 0.1) * self.logicalDpiX() / 72

        self.exporting, self.abort_export = True, False
        self.timer.stop()
        self.play_btn.setText("Abort (0%)")
        for w in (self.time_box, self.frame_box, self.prev_btn, self.next_btn, self.slider):
            w.setEnabled(False)
        self.update_markers()
        QApplication.setOverrideCursor(Qt.WaitCursor)

        def progress(k, n, img):
            if k % 5 == 0 or k == n:
                self.play_btn.setText(f"Abort ({100 * k // n}%)")
                self.slider.setValue(int(frames[k - 1]))
                if k % 10 == 0:
                    self.image.setImage(img, autoLevels=False, levels=(0, 255))
                QApplication.processEvents()
            return not self.abort_export

        written, error = 0, None
        try:
            written = write_marked_video(filename, v, frames, self.t, state, px_per_point, rate,
                                         int(quality), progress)
        except Exception as e:     # noqa: BLE001  shown to the user
            error = e
        finally:
            QApplication.restoreOverrideCursor()
            self.exporting = False
            self.play_btn.setText("Play")
            for w in (self.time_box, self.frame_box, self.prev_btn, self.next_btn, self.slider):
                w.setEnabled(True)
            self.on_info()
        self.last_export = (written, frames.size, error)
        if getattr(self, "quiet", False):
            return
        if error is not None:
            QMessageBox.warning(self, "Save failed", str(error))
        elif self.abort_export:
            QMessageBox.warning(self, "Save", f"Aborted after {written} of {frames.size} frames. "
                                              f"The partial video is in {filename}.")
        else:
            QMessageBox.information(self, "Save", f"{written} frames saved in {filename}.")

    def toggle_play(self):
        if self.exporting:
            self.abort_export = True
            return
        if self.session.video is None:
            return
        if self.timer.isActive():
            self._stop()
        else:
            self.play_btn.setText("Pause")
            self.timer.start()

    def cleanup(self):
        self.abort_export = True
        self.timer.stop()
        for sig, fn in self._connections:
            sig.disconnect(fn)
        self.session.set_video(None)
