"""Pose Fix window: parameters, Preview and Save As for the selected body part."""
from __future__ import annotations

import warnings

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDoubleSpinBox, QGridLayout,
                               QHBoxLayout, QInputDialog, QLabel, QMessageBox, QPushButton, QSpinBox)

from ..session import Session
from .fix import auto_jump_threshold, auto_seed_width, pose_fix

HELP = ("After Preview\n"
        "Pose:   Ctrl+click: add / remove a jump.\n"
        "            Shift+click: confirm / reject a segment.\n"
        "Video:  Drag: move the raw or previewed point.\n"
        "            Ctrl+click: add a point.  Shift+click: remove it.")


class PoseFixDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.session = Session.instance()
        self.setWindowTitle("Pose Fix")
        self.quiet = False            # True: no message boxes (scripted checks)
        g = QGridLayout(self)

        self.thresh = QDoubleSpinBox(decimals=1, minimum=0.1, maximum=1e5, value=20)
        self.thresh.setPrefix("Jump thresh: ")
        self.thresh.setSuffix(" px")
        g.addWidget(self.thresh, 0, 0)
        self.width = QSpinBox(minimum=1, maximum=10 ** 8, value=60)
        self.width.setPrefix("Seed width: ")
        self.width.setSuffix(" frames")
        g.addWidget(self.width, 0, 1)

        b = QPushButton("Auto jump thresh")
        b.clicked.connect(self.auto_thresh)
        g.addWidget(b, 1, 0)
        b = QPushButton("Auto seed width")
        b.clicked.connect(self.auto_width)
        g.addWidget(b, 1, 1)
        # fill missing frames (NaN) by the interpolation; applies at once
        self.fill_gaps = QCheckBox("Fill gaps")
        self.fill_gaps.setToolTip("Interpolate across missing (NaN) frames too")
        self.fill_gaps.toggled.connect(self._fill_gaps_changed)
        # "Up to": fill only the gaps up to the max gap
        self.gap_limit = QCheckBox("Up to")
        self.gap_limit.setToolTip("Fill only the gaps up to the max gap")
        self.gap_limit.toggled.connect(self._fill_gaps_changed)
        self.gap_width = QSpinBox(minimum=1, maximum=10 ** 8, value=4)
        self.gap_width.setPrefix("Max gap: ")
        self.gap_width.setSuffix(" frame")
        self.gap_width.valueChanged.connect(self._fill_gaps_changed)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.fill_gaps)
        row.addWidget(self.gap_limit)
        row.addStretch()
        g.addLayout(row, 2, 0)
        g.addWidget(self.gap_width, 2, 1)
        self._enable_gap_limit()
        b = QPushButton("Preview")
        b.clicked.connect(self.preview)
        g.addWidget(b, 3, 0)
        b = QPushButton("Save As")
        b.clicked.connect(lambda: self.save_as())
        g.addWidget(b, 3, 1)

        self.show_labels = QCheckBox("Show segment labels")
        self.show_attn = QCheckBox("Show attention signs")
        for c in (self.show_labels, self.show_attn):
            c.setEnabled(False)
            c.toggled.connect(self._show_changed)
        g.addWidget(self.show_labels, 4, 0)
        g.addWidget(self.show_attn, 4, 1)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        g.addWidget(self.status, 5, 0, 1, 2)
        g.addWidget(QLabel(HELP), 6, 0, 1, 2)

        pose = self.session.pose
        if pose is not None and pose.has_preview(pose.seg_bodypart):   # window re-opened
            self._enable_checks(pose.show_labels, pose.show_attn)
            for w in (self.fill_gaps, self.gap_limit, self.gap_width):
                w.blockSignals(True)
            self.fill_gaps.setChecked(pose.fill_gaps)
            self.gap_limit.setChecked(pose.max_gap is not None)
            if pose.max_gap is not None:
                self.gap_width.setValue(int(pose.max_gap))
            for w in (self.fill_gaps, self.gap_limit, self.gap_width):
                w.blockSignals(False)
            self._enable_gap_limit()
        elif pose is not None:
            pose.fill_gaps = False
            pose.max_gap = None
        self.auto_thresh()
        self.auto_width()

    def _xy(self):
        pose = self.session.pose
        return pose.xy(pose.selected)

    def _tell(self, title, msg, icon=QMessageBox.Warning):
        self.status.setText(msg)
        if not self.quiet:
            QMessageBox(icon, title, msg, parent=self).exec()

    def auto_thresh(self):
        if self.session.pose is None:
            return
        try:
            thr, method = auto_jump_threshold(*self._xy())
        except ValueError as e:
            self.status.setText(f"Auto jump thresh: {e}")
            return
        self.thresh.setValue(round(thr, 1))
        self.status.setText(f"Jump threshold {thr:.1f} px ({method}).")

    def auto_width(self):
        if self.session.pose is None:
            return
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            width = auto_seed_width(*self._xy(), self.thresh.value())
        self.width.setValue(int(width))
        if w:
            self.status.setText(str(w[0].message))

    def _enable_checks(self, labels: bool, attn: bool):
        for c, on in ((self.show_labels, labels), (self.show_attn, attn)):
            c.blockSignals(True)
            c.setChecked(on)
            c.setEnabled(True)
            c.blockSignals(False)

    def preview(self):
        pose = self.session.pose
        if pose is None:
            return
        if pose.temp is not None and not self.quiet:
            answer = QMessageBox.question(self, "Confirm discard",
                                          f"Discard the previous preview for {pose.seg_bodypart} "
                                          "and its edits?")
            if answer != QMessageBox.Yes:
                return
        part = pose.selected
        thr, width = self.thresh.value(), self.width.value()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, _, _, seg = pose_fix(*pose.xy(part), thr, width)
            pose.seg, pose.seg_bodypart, pose.point_edit = seg, part, None
            self._set_fill_gaps(pose)
            pose.refresh_preview()
        finally:
            QApplication.restoreOverrideCursor()
        pose.preview_params = (thr, width)
        pose.show_labels = pose.show_attn = True
        self._enable_checks(True, True)
        good = int((seg.flag > 0).sum())
        self.status.setText(f"{seg.n} segments, {good} good ({int((seg.flag == 2).sum())} seeds), "
                            f"{int(seg.conflict.sum())} conflicts.")
        self.session.pose_changed.emit("preview")

    def _enable_gap_limit(self):
        """The "Up to" box and the max gap are used only with Fill gaps."""
        on = self.fill_gaps.isChecked()
        self.gap_limit.setEnabled(on)
        self.gap_width.setEnabled(on)

    def _set_fill_gaps(self, pose):
        pose.fill_gaps = self.fill_gaps.isChecked()
        pose.max_gap = self.gap_width.value() if self.gap_limit.isChecked() else None

    def _fill_gaps_changed(self, *_):
        """Redraw the preview with or without the gaps filled."""
        self._enable_gap_limit()
        pose = self.session.pose
        if pose is None:
            return
        self._set_fill_gaps(pose)
        if pose.seg is not None and pose.temp is not None:
            pose.refresh_preview()
            self.session.pose_changed.emit("preview")

    def _show_changed(self):
        pose = self.session.pose
        if pose is None:
            return
        pose.show_labels = self.show_labels.isChecked()
        pose.show_attn = self.show_attn.isChecked()
        self.session.pose_changed.emit("preview")

    def save_as(self, name: str | None = None):
        pose = self.session.pose
        if pose is None:
            return
        if not pose.has_preview():
            self._tell("Save As", "Preview first (the preview belongs to another body part)."
                       if pose.temp is not None else "Preview first.")
            return
        thr, width = pose.preview_params
        default = f"{pose.selected}_FixJ{thr:g}W{int(width)}"
        if name is None:
            name, ok = QInputDialog.getText(self, "Save As", "Name of the new body part:", text=default)
            if not ok or not name.strip():
                return
        name = name.strip()
        if name in pose.parts and not self.quiet:
            if QMessageBox.question(self, "Save As", f"{name} exists. Overwrite?") != QMessageBox.Yes:
                return
        pose.commit_preview(name)
        self.show_labels.setEnabled(False)
        self.show_attn.setEnabled(False)
        self.session.pose_changed.emit("commit")

    def done(self, result):
        """Closing discards an unsaved preview."""
        pose = self.session.pose
        if pose is not None and pose.temp is not None:
            pose.clear_preview()
            self.session.pose_changed.emit("preview")
        super().done(result)
