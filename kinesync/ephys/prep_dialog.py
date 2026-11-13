"""Ephys Pre-Process window (port of +Ephys/ephys_prep_GUI.m). The source is
the data type selected in the Ephys window when Preview or Apply is clicked;
Apply adds a new processed type."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QGridLayout,
                               QMessageBox, QProgressDialog, QPushButton, QSpinBox)

from ..mathutil import mround
from ..session import Session
from .prep import PrepError, ephys_prep

FILTERS = [("High pass", "highpass"), ("Low pass", "lowpass"), ("Band pass", "bandpass"), ("Band stop", "bandstop")]
DEFAULTS = dict(FilterType="highpass", HighPassFreq=500.0, LowPassFreq=5000.0, FiltFilt=False,
                Rectify=True, DownSampleRate=200.0)
DEFAULT_SMOOTH = 250


class PrepDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.session = s = Session.instance()
        self.setWindowTitle("Ephys Pre-Process")
        self.quiet = False      # True: no questions (scripted checks)
        g = QGridLayout(self)
        self.chk_filter = QCheckBox("Filter", checked=True)
        self.filter_type = QComboBox()
        for label, value in FILTERS:
            self.filter_type.addItem(label, value)
        self.chk_filtfilt = QCheckBox("FiltFilt")
        g.addWidget(self.chk_filter, 0, 0)
        g.addWidget(self.filter_type, 0, 1)
        g.addWidget(self.chk_filtfilt, 0, 2)
        self.high = QDoubleSpinBox(decimals=1, minimum=0.1, maximum=1e6, value=500, suffix=" Hz")
        self.low = QDoubleSpinBox(decimals=1, minimum=0.1, maximum=1e6, value=5000, suffix=" Hz")
        g.addWidget(self.high, 1, 1)
        g.addWidget(self.low, 1, 2)
        self.chk_rectify = QCheckBox("Rectify", checked=True)
        g.addWidget(self.chk_rectify, 2, 0)
        self.chk_smooth = QCheckBox("Fast smooth")
        self.smooth = QSpinBox(minimum=1, maximum=10 ** 7, value=DEFAULT_SMOOTH)
        self.smooth.setPrefix("Moving average window: ")
        self.smooth.setSuffix(" samples")
        g.addWidget(self.chk_smooth, 3, 0)
        g.addWidget(self.smooth, 3, 1, 1, 2)
        self.chk_down = QCheckBox("Down sample", checked=True)
        self.down = QDoubleSpinBox(decimals=1, minimum=0.1, maximum=1e6, value=200)
        self.down.setPrefix("Sample rate: ")
        self.down.setSuffix(" Hz")
        g.addWidget(self.chk_down, 4, 0)
        g.addWidget(self.down, 4, 1, 1, 2)
        for text, fn, col in (("Preview", self.preview, 0), ("Apply && Close", self.apply, 1),
                              ("Cancel", self.reject, 2)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            g.addWidget(b, 5, col)
        for w in (self.chk_filter, self.chk_smooth, self.chk_down):
            w.toggled.connect(self.update_enable)
        self.filter_type.currentIndexChanged.connect(self.update_enable)
        self.update_enable()
        self._last_type = None
        s.ephys_changed.connect(self.show_type_parameters)
        self.show_type_parameters()

    # ---- parameters -----------------------------------------------------------------
    def show_type_parameters(self):
        """The settings the selected type was made with, or the defaults (Raw)."""
        rec = self.session.ephys
        if rec is None:
            return
        label = rec.selected_type
        if label == self._last_type:
            return
        self._last_type = label
        params = dict(DEFAULTS)
        if label.startswith("Processed"):
            p = rec.processed[int(label.split()[1]) - 1]["parameters"]
            if p:
                params = p
        self.set_parameters(params)

    def set_parameters(self, p: dict):
        has_high, has_low = "HighPassFreq" in p, "LowPassFreq" in p
        self.chk_filter.setChecked("FilterType" in p or has_high or has_low)
        kind = p.get("FilterType") or ("bandpass" if has_high and has_low else "lowpass" if has_low else "highpass")
        self.filter_type.setCurrentIndex([v for _, v in FILTERS].index(kind))
        self.high.setValue(p.get("HighPassFreq", DEFAULTS["HighPassFreq"]))
        self.low.setValue(p.get("LowPassFreq", DEFAULTS["LowPassFreq"]))
        self.chk_filtfilt.setChecked(bool(p.get("FiltFilt", DEFAULTS["FiltFilt"])))
        self.chk_rectify.setChecked(bool(p.get("Rectify", False)))
        self.chk_smooth.setChecked("SmoothWindow" in p)
        self.smooth.setValue(int(p.get("SmoothWindow", DEFAULT_SMOOTH)))
        self.chk_down.setChecked("DownSampleRate" in p)
        self.down.setValue(p.get("DownSampleRate", DEFAULTS["DownSampleRate"]))
        self.update_enable()

    def update_enable(self, *_):
        on = self.chk_filter.isChecked()
        kind = self.filter_type.currentData()
        self.filter_type.setEnabled(on)
        self.chk_filtfilt.setEnabled(on)
        self.high.setEnabled(on and kind != "lowpass")
        self.low.setEnabled(on and kind != "highpass")
        signs = "<>" if kind == "bandstop" else "><"    # the frequencies kept
        self.high.setPrefix(signs[0] + " ")
        self.low.setPrefix(signs[1] + " ")
        self.smooth.setEnabled(self.chk_smooth.isChecked())
        self.down.setEnabled(self.chk_down.isChecked())

    def parameters(self) -> dict:
        p = {}
        if self.chk_filter.isChecked():
            p["FilterType"] = self.filter_type.currentData()
            if self.high.isEnabled():
                p["HighPassFreq"] = self.high.value()
            if self.low.isEnabled():
                p["LowPassFreq"] = self.low.value()
            p["FiltFilt"] = self.chk_filtfilt.isChecked()
        p["Rectify"] = self.chk_rectify.isChecked()
        if self.chk_smooth.isChecked():
            p["SmoothWindow"] = self.smooth.value()
        if self.chk_down.isChecked():
            p["DownSampleRate"] = self.down.value()
        return p

    def _valid(self, src, p) -> bool:
        nyquist = src.sample_rate / 2
        problems = []
        if p.get("HighPassFreq", 0) >= nyquist:
            problems.append(f"High pass {p['HighPassFreq']:g} Hz")
        if p.get("LowPassFreq", 0) >= nyquist:
            problems.append(f"Low pass {p['LowPassFreq']:g} Hz")
        if p.get("DownSampleRate", 0) > src.sample_rate:
            problems.append(f"Down sample {p['DownSampleRate']:g} Hz")
        if problems:
            QMessageBox.warning(self, "Pre-Process", f"{', '.join(problems)}: too high for the selected "
                                f"data ({src.sample_rate:g} Hz, Nyquist {nyquist:g} Hz).")
            return False
        if "HighPassFreq" in p and "LowPassFreq" in p and p["HighPassFreq"] == p["LowPassFreq"]:
            QMessageBox.warning(self, "Pre-Process", "High and Low must differ for a band filter.")
            return False
        if "SmoothWindow" in p and "DownSampleRate" in p and not self.quiet:
            spacing = src.sample_rate / p["DownSampleRate"]
            if p["SmoothWindow"] < spacing:
                answer = QMessageBox.warning(
                    self, "Pre-Process",
                    f"The {p['SmoothWindow']:g}-sample smooth window is shorter than the {spacing:g} samples "
                    f"between down-sampled points ({src.sample_rate:g} Hz to {p['DownSampleRate']:g} Hz), so "
                    "some samples are skipped and fast changes alias. Without Fast smooth, the window is "
                    f"{max(1, mround(2.5 * spacing))} samples (2.5 times the spacing).",
                    QMessageBox.Ok | QMessageBox.Cancel, QMessageBox.Cancel)
                return answer == QMessageBox.Ok
        return True

    # ---- preview / apply ----------------------------------------------------------------
    def preview(self):
        rec = self.session.ephys
        src = rec.current_source() if rec is not None else None
        if src is None:
            return
        p = self.parameters()
        if not self._valid(src, p):
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            x, t = ephys_prep(src.channel(rec.selected_channel), src.t, p, src.sample_rate)
        except PrepError as e:
            QMessageBox.warning(self, "Pre-Process", str(e))
            return
        finally:
            QApplication.restoreOverrideCursor()
        rec.temp = dict(t=t, data=x)
        self.session.ephys_changed.emit()

    def apply(self):
        rec = self.session.ephys
        src = rec.current_source() if rec is not None else None
        if src is None:
            self.reject()
            return
        p = self.parameters()
        if not self._valid(src, p):
            return
        bar = QProgressDialog("Processing…", None, 0, src.n_channels, self)
        bar.setWindowTitle("Pre-Process")
        bar.setMinimumDuration(300)
        bar.setWindowModality(Qt.WindowModal)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        cols, t = [], None
        try:
            for i in range(src.n_channels):
                bar.setValue(i)
                bar.setLabelText(f"Channel {i + 1} of {src.n_channels}")
                QApplication.processEvents()
                x, t = ephys_prep(src.channel(i), src.t, p, src.sample_rate)
                cols.append(x.astype(np.float32))
        except PrepError as e:
            QMessageBox.warning(self, "Pre-Process", str(e))
            return
        finally:
            QApplication.restoreOverrideCursor()
            bar.close()
        p["Source"] = src.label
        rec.processed.append(dict(data=np.column_stack(cols), t=t,
                                  sample_rate=p.get("DownSampleRate", src.sample_rate), parameters=p))
        rec.selected_type = rec.types()[-1]
        rec.temp = None
        self.accept()

    def done(self, result):
        try:
            self.session.ephys_changed.disconnect(self.show_type_parameters)
        except (RuntimeError, TypeError):
            pass
        super().done(result)
