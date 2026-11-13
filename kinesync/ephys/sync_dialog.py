"""Synchronize: pair the events of a digital channel (camera TTLs) with video
frames. Each pair is an anchor; every frame then gets an ephys time from
convert_time (linear between anchors, the straight-line fit outside)."""
from __future__ import annotations

import warnings

import numpy as np
from PySide6.QtWidgets import (QComboBox, QDialog, QGridLayout, QLabel, QLineEdit, QMessageBox,
                               QPushButton)

from .. import styles
from ..session import Session, Sync
from ..timing import ResidualWarning, convert_time, parse_frames
from ..widgets import bold_label
from .recording import ttl_stats

PRESETS = {"All frames": "0:end", "Start and stop": "0, end", "Manual selection": ""}
EDGES = [("Rising edge", "rising"), ("Falling edge", "falling"), ("Rising and falling edge", "both")]


class SyncDialog(QDialog):
    def __init__(self, parent=None, selected: int = -1):
        super().__init__(parent)
        self.session = s = Session.instance()
        self.quiet = False          # True: no message box (scripted checks)
        self.last_message = ""
        self.setWindowTitle("Synchronize")
        self.resize(520, 200)

        g = QGridLayout(self)
        g.setHorizontalSpacing(20)
        g.addWidget(bold_label("Ephys"), 0, 0)
        g.addWidget(bold_label("Video/Pose/Behavior"), 0, 1)

        self.channel = QComboBox()
        self.channel.currentIndexChanged.connect(self.update_counts)
        g.addWidget(self.channel, 1, 0)
        self.edge = QComboBox()
        for label, value in EDGES:
            self.edge.addItem(label, value)
        self.edge.currentIndexChanged.connect(self.update_counts)
        g.addWidget(self.edge, 2, 0)
        self.event_count = QLabel()
        g.addWidget(self.event_count, 3, 0)

        self.method = QComboBox()
        self.method.addItems(list(PRESETS))
        self.method.currentTextChanged.connect(self._method_changed)
        g.addWidget(self.method, 1, 1)
        self.frames = QLineEdit(PRESETS["All frames"])
        self.frames.setToolTip("Frame index (0-based) for each event: 'end' is the last frame, "
                               "'nan' drops an event without a frame, nan(5) drops five.\n"
                               "Examples: 0:end   0, end   nan 0:end   0:1999 nan(5) 2000:end")
        self.frames.textEdited.connect(self._frames_edited)
        g.addWidget(self.frames, 2, 1)
        self.frame_count = QLabel()
        self.frame_count.setWordWrap(True)
        g.addWidget(self.frame_count, 3, 1)

        self.sync_btn = QPushButton("Synchronize")
        self.sync_btn.clicked.connect(self.synchronize)
        g.addWidget(self.sync_btn, 4, 0, 1, 2)

        self._show_saved()
        self.refresh(selected)
        s.ephys_changed.connect(self.refresh)
        s.info_changed.connect(self.refresh)
        s.windows_changed.connect(self.refresh)
        s.pose_changed.connect(self.refresh)

    # ---- lists and counts ---------------------------------------------------
    def _digital(self):
        rec = self.session.ephys
        return rec.digital if rec is not None else []

    def _show_saved(self):
        y = self.session.sync
        if y is None:
            return
        self.edge.setCurrentIndex([v for _, v in EDGES].index(y.edge))
        self.method.blockSignals(True)
        self.method.setCurrentText(y.method)
        self.method.blockSignals(False)
        self.frames.setText(y.frames)

    def refresh(self, selected=-1):
        """Channel list; the selection is kept by name, else the synchronized
        channel, else `selected` (shown in the Ephys window), else the first."""
        digital = self._digital()
        old = self.channel.currentText().split(":")[0]
        if not old and self.session.sync is not None:
            old = self.session.sync.digital_channel_name
        self.channel.blockSignals(True)
        self.channel.clear()
        if not digital:
            self.channel.addItem("No digital channel")
            self.channel.setEnabled(False)
        else:
            self.channel.addItems([ttl_stats(c)[0] for c in digital])
            names = [c.name for c in digital]
            k = names.index(old) if old in names else (selected if isinstance(selected, int)
                                                        and 0 <= selected < len(digital) else 0)
            self.channel.setCurrentIndex(k)
            self.channel.setEnabled(True)
        self.channel.blockSignals(False)
        self.update_counts()

    def _events(self) -> np.ndarray:
        digital = self._digital()
        k = self.channel.currentIndex()
        if not digital or k < 0:
            return np.zeros(0)
        return digital[k].events(self.edge.currentData())

    def _n_frames(self) -> int:
        counts = self.session.frame_counts()
        return max(counts.values()) if counts else 0

    def update_counts(self, *_):
        events = self._events()
        self.event_count.setText(f"{events.size} events")
        n = self._n_frames()
        red = f"color: rgb{styles.ERROR_TEXT}"
        counts = self.session.frame_counts()
        of = str(n) if len(set(counts.values())) <= 1 else \
            ", ".join(f"{k} {v}" for k, v in counts.items())
        if n == 0:
            self.frame_count.setText("No Video, Pose or Behavior data")
            self.frame_count.setStyleSheet(red)
            self.sync_btn.setEnabled(False)
            return
        frames, problem = parse_frames(self.frames.text(), n)
        if problem:
            self.frame_count.setText(problem)
            self.frame_count.setStyleSheet(red)
        else:
            dropped = int(np.isnan(frames).sum())
            text = f"{frames.size - dropped} frames"
            if dropped:
                text += f", {dropped} dropped"
            self.frame_count.setText(f"{text} (of {of})")
            self.frame_count.setStyleSheet(red if frames.size != events.size else "")
        self.sync_btn.setEnabled(not problem and events.size > 0)

    def _method_changed(self, method: str):
        self.frames.setText(PRESETS[method])
        self.update_counts()

    def _frames_edited(self, text: str):
        if text != PRESETS[self.method.currentText()]:
            self.method.blockSignals(True)
            self.method.setCurrentText("Manual selection")
            self.method.blockSignals(False)
        self.update_counts()

    # ---- synchronize ------------------------------------------------------------
    def _refuse(self, msg: str):
        self.last_message = msg
        if not self.quiet:
            QMessageBox.warning(self, "Synchronize", msg)

    def synchronize(self):
        self.last_message = ""
        events = self._events()
        n = self._n_frames()
        frames, problem = parse_frames(self.frames.text(), n)
        if problem:
            return self._refuse(problem)
        ch = self._digital()[self.channel.currentIndex()]
        if frames.size != events.size:
            return self._refuse(
                f"{ch.name} has {events.size} events ({self.edge.currentText().lower()}) "
                f"but the frame list has {frames.size} entries. They must match: select "
                "frames, or use nan for events without a frame.")
        keep = ~np.isnan(frames)
        if keep.sum() < 2:
            return self._refuse("At least two frames must be paired with events.")
        source, target = frames[keep], events[keep]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ResidualWarning)
                sync_time, info = convert_time(np.arange(n), source, target)
        except ValueError as e:
            return self._refuse(str(e))

        s = self.session
        s.set_sync(Sync(method=self.method.currentText(), frames=self.frames.text(),
                        sync_video_time=sync_time, video_anchor=source.astype(int),
                        ephys_anchor=target, digital_channel_name=ch.name,
                        edge=self.edge.currentData()))
        msg = (f"{n} frames synchronized to {ch.name} with {info.n_anchors} anchors. "
               f"Frame rate {1 / np.median(np.diff(sync_time)):.6g} Hz; anchors are within "
               f"{1e3 * info.residual_max:.3g} ms of a straight line (rms {1e3 * info.residual_rms:.3g} ms).")
        icon = QMessageBox.Information
        if info.residual_max > 1e-3:
            msg += " Over 1 ms: check for missing or extra pulses, or the wrong channel."
            icon = QMessageBox.Warning
        if s.typed_frame_rate > 0:
            msg += (f" The typed-in frame rate ({s.typed_frame_rate:g} Hz) still overrides it: clear "
                    "the frame rate box to use the synchronization.")
            icon = QMessageBox.Warning
        self.last_message = msg
        if not self.quiet:
            QMessageBox(icon, "Synchronize", msg, parent=self.parentWidget()).exec()
        self.accept()      # synchronized: the window closes

    def done(self, result):
        s = self.session
        for sig in (s.ephys_changed, s.info_changed, s.windows_changed, s.pose_changed):
            try:
                sig.disconnect(self.refresh)
            except (RuntimeError, TypeError):
                pass
        super().done(result)
