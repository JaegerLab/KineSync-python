"""Session files (.h5): the open modules with their data, settings and window
positions, the frame rate, time and zoom.

    attrs fileFormat='KineSync session', formatVersion=1
    frame_rate (typed, 0 = automatic), current_time, zoom
    windows/<module>  window geometry
    video  {filename, frame}
    ephys  recording metadata + how to read it again + processed types + sync
    pose   body parts, frame index, Pose Fix preview
    behav  as a behavior file

Raw ephys data are not copied into the session: they are read again from the
recording files. Processed types are saved.
"""
from __future__ import annotations

import base64
import os

import numpy as np
from PySide6.QtCore import QByteArray, Qt
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QDialog, QDialogButtonBox,
                               QFileDialog, QLabel, QListWidget, QMessageBox, QVBoxLayout)

from . import h5io
from .session import MODULE_NAMES, MODULES, Session

FORMAT, VERSION = "KineSync session", 1


# ==========================================================================
# module data <-> dict
# ==========================================================================
def _ephys_dict(s):
    from .ephys.files import metadata
    rec = s.ephys
    d = metadata(rec, s.sync)
    d["has_raw"] = rec.has_raw
    d["t_raw"] = rec.t if rec.has_raw else np.zeros(0)
    d["processed"] = [dict(data=np.asarray(p["data"], np.float32), t=np.asarray(p["t"], float),
                           sample_rate=p["sample_rate"], parameters=p["parameters"]) for p in rec.processed]
    return d


def _ephys_from_dict(d, warnings: list):
    from .ephys.files import sync_from_dict
    from .ephys.open_folder import reopen
    from .ephys.recording import DigitalChannel, Recording
    rec = None
    if d.get("has_raw") and d.get("spec"):
        try:
            rec = reopen(d["spec"])
        except Exception as e:      # noqa: BLE001  files moved or unreadable: keep the rest
            warnings.append(f"Ephys raw data could not be read again ({e}). Processed data were restored.")
    if rec is None:
        digital = [DigitalChannel(x["name"], np.asarray(x["rise"], float), np.asarray(x["fall"], float))
                   for x in d.get("digital", [])]
        rec = Recording(d.get("files", []), d["display_name"], d["sample_rate"], d["channel_names"],
                        d["units"], np.zeros(0), None, digital, spec=d.get("spec") or {})
    rec.display_name = d["display_name"]
    for p in d.get("processed", []):
        rec.processed.append(dict(data=np.asarray(p["data"], np.float32), t=np.asarray(p["t"], float),
                                  sample_rate=float(p["sample_rate"]), parameters=p.get("parameters") or {}))
    rec.channel_map = d.get("channel_map")
    rec.sort_by = d.get("sort_by", "")
    rec.selected_type = d.get("selected_type", "Raw")
    rec.selected_channel = int(d.get("selected_channel", 0))
    return rec, sync_from_dict(d.get("sync"))


def _pose_dict(pose):
    d = dict(names=pose.bodyparts, parts=[pose.parts[n] for n in pose.bodyparts],
             frame_index=pose.frame_index, filename=pose.filename, source_file=pose.source_file,
             scorer=pose.scorer, selected=pose.selected)
    if pose.seg is not None and pose.temp is not None:
        s = pose.seg
        d["preview"] = dict(seg_bodypart=pose.seg_bodypart, temp=pose.temp,
                            add_x=pose.point_edit.add_x, add_y=pose.point_edit.add_y,
                            removed=pose.point_edit.removed.astype(np.uint8),
                            start=s.start, stop=s.stop, flag=s.flag, is_new=s.is_new.astype(np.uint8),
                            round=s.round, err=s.err, conflict=s.conflict.astype(np.uint8),
                            suggestion=s.suggestion, suggest_at=s.suggest_at, n_frames=s.n_frames,
                            jump_thresh=s.jump_thresh, seed_width=s.seed_width,
                            params=list(pose.preview_params), show_labels=pose.show_labels,
                            show_attn=pose.show_attn, fill_gaps=pose.fill_gaps,
                            max_gap=0 if pose.max_gap is None else int(pose.max_gap))
    return d


def _pose_from_dict(d):
    from .pose.data import PoseData
    from .pose.fix import PointEdit, Segments
    parts = {n: np.asarray(a, float) for n, a in zip(d["names"], d["parts"])}
    pose = PoseData(parts, d.get("filename", ""), d.get("scorer", "KineSync"), d.get("frame_index"))
    pose.source_file = d.get("source_file", pose.filename)
    if d.get("selected") in parts:
        pose.selected = d["selected"]
    p = d.get("preview")
    if p:
        pose.seg = Segments(start=np.asarray(p["start"], int), stop=np.asarray(p["stop"], int),
                            flag=np.asarray(p["flag"], int), is_new=np.asarray(p["is_new"], bool),
                            round=np.asarray(p["round"], float), err=np.asarray(p["err"], float),
                            conflict=np.asarray(p["conflict"], bool), suggestion=list(p["suggestion"]),
                            suggest_at=np.asarray(p["suggest_at"], float), n_frames=int(p["n_frames"]),
                            jump_thresh=float(p["jump_thresh"]), seed_width=float(p["seed_width"]))
        pose.seg_bodypart = p["seg_bodypart"]
        pose.point_edit = PointEdit(np.asarray(p["add_x"], float), np.asarray(p["add_y"], float),
                                    np.asarray(p["removed"], bool))
        pose.temp = np.asarray(p["temp"], float)
        pose.preview_params = tuple(p.get("params", (np.nan, np.nan)))
        pose.show_labels = bool(p.get("show_labels", True))
        pose.show_attn = bool(p.get("show_attn", True))
        pose.fill_gaps = bool(p.get("fill_gaps", False))
        pose.max_gap = int(p.get("max_gap", 0)) or None      # 0: no limit
    return pose


def _behav_dict(g, frame_rate):
    d = dict(bodypart=[dict(name=b.name, raw_x=b.raw_x, raw_y=b.raw_y, thresh=dict(b.thresh))
                       for b in g.bodyparts],
             selection=dict(g.selection), mask=g.mask.astype(np.uint8), mask_param=g.mask_param,
             eta=g.eta, source=g.source, filename=g.filename, display_name=g.display_name,
             source_file=g.source_file, resolution=g.resolution, min_interval=g.min_interval,
             frame_rate=frame_rate)
    return d


# ==========================================================================
# write / read
# ==========================================================================
def write_session(filename: str, modules: list[str]):
    s = Session.instance()
    obj = dict(frame_rate=s.typed_frame_rate, current_time=s.current_time, zoom=list(s.zoom),
               modules=list(modules), windows={})
    for m in modules:
        w = s.windows.get(m)
        if w is not None:
            obj["windows"][m] = base64.b64encode(bytes(w.saveGeometry())).decode()
    if "video" in modules and s.video is not None:
        w = s.windows.get("video")
        obj["video"] = dict(filename=s.video.filename, frame=int(getattr(w, "frame_idx", 0)))
    if "ephys" in modules and s.ephys is not None:
        obj["ephys"] = _ephys_dict(s)
    if "pose" in modules and s.pose is not None:
        obj["pose"] = _pose_dict(s.pose)
    if "behav" in modules and s.behav is not None:
        obj["behav"] = _behav_dict(s.behav, s.frame_rate()[0])
    h5io.save(filename, FORMAT, VERSION, obj)


def read_session(filename: str) -> dict:
    obj = h5io.load(filename, FORMAT, VERSION)
    for key in ("frame_rate", "current_time", "zoom", "modules"):
        if key not in obj:
            raise h5io.FileFormatError(f"{os.path.basename(filename)} is incomplete: {key} missing.")
    unknown = set(obj["modules"]) - set(MODULES)
    if unknown:
        raise h5io.FileFormatError(f"Unknown modules: {', '.join(unknown)}")
    if not obj["zoom"][1] > obj["zoom"][0]:
        raise h5io.FileFormatError("Saved zoom limits must be increasing.")
    return obj


def restore_session(obj: dict) -> list[str]:
    """Close every module window, then open the saved modules with their data.
    Returns warnings for the user."""
    from .windows import open_module, open_windows
    s = Session.instance()
    warnings: list[str] = []
    s.closing_all = True
    try:
        for _, w, sub in open_windows():
            if not sub:
                w.close()
    finally:
        s.closing_all = False
    s.reset()
    s.typed_frame_rate = float(obj["frame_rate"])
    if "video" in obj:
        from .video.reader import VideoReader
        try:
            s.video = VideoReader(obj["video"]["filename"])
        except Exception as e:     # noqa: BLE001
            warnings.append(f"The video could not be opened ({e}).")
    if "ephys" in obj:
        s.ephys, s.sync = _ephys_from_dict(obj["ephys"], warnings)
    if "pose" in obj:
        s.pose = _pose_from_dict(obj["pose"])
    if "behav" in obj:
        from .behav.data import behav_from_dict
        d = obj["behav"]
        s.behav = behav_from_dict(d)
        s.behav.display_name = d.get("display_name", "")
        s.behav.source_file = d.get("source_file", "")
    for m in obj["modules"]:
        w = open_module(m)
        geometry = obj.get("windows", {}).get(m)
        if geometry:
            w.restoreGeometry(QByteArray(base64.b64decode(geometry)))
    s.info_changed.emit()
    s.ephys_changed.emit()
    s.pose_changed.emit("load")
    s.mask_changed.emit()
    s.zoom = tuple(obj["zoom"])
    s.current_time = float(obj["current_time"])
    s.zoom_changed.emit(*s.zoom)
    s.time_changed.emit(s.current_time)
    return warnings


# ==========================================================================
# dialogs
# ==========================================================================
def save_session_dialog(parent):
    from .windows import open_windows
    s = Session.instance()
    modules = [m for m, _, sub in open_windows() if not sub]
    if not modules:
        QMessageBox.information(parent, "Save session", "No module window is open: there is nothing to save.")
        return
    dlg = QDialog(parent)
    dlg.setWindowTitle("Save session")
    lay = QVBoxLayout(dlg)
    lay.addWidget(QLabel("Modules to save:"))
    lst = QListWidget()
    lst.setSelectionMode(QAbstractItemView.MultiSelection)
    lst.addItems([MODULE_NAMES[m] for m in modules])
    lst.selectAll()
    lay.addWidget(lst)
    bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    lay.addWidget(bb)
    if dlg.exec() != QDialog.Accepted:
        return
    chosen = [modules[lst.row(i)] for i in lst.selectedItems()]
    if not chosen:
        return
    filename, _ = QFileDialog.getSaveFileName(parent, "Save session", s.default_path, "KineSync session (*.h5)")
    if not filename:
        return
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        write_session(filename, sorted(chosen, key=MODULES.index))
    finally:
        QApplication.restoreOverrideCursor()
    s.remember_path(filename)
    QMessageBox.information(parent, "Save session", f"Session saved in {filename}")


def load_session_dialog(parent):
    from .windows import open_windows
    s = Session.instance()
    filename, _ = QFileDialog.getOpenFileName(parent, "Load session", s.default_path, "KineSync session (*.h5)")
    if not filename:
        return
    try:
        obj = read_session(filename)
    except (h5io.FileFormatError, OSError) as e:
        QMessageBox.warning(parent, "Load session", str(e))
        return
    if any(not sub for _, _, sub in open_windows()):
        if QMessageBox.question(parent, "Load session", "Loading a session closes all module windows.",
                                QMessageBox.Ok | QMessageBox.Cancel) != QMessageBox.Ok:
            return
    s.remember_path(filename)
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        warnings = restore_session(obj)
    finally:
        QApplication.restoreOverrideCursor()
    if warnings:
        QMessageBox.warning(None, "Load session", "\n".join(warnings))
