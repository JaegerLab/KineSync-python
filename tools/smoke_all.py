"""End-to-end check of every module with the real windows, on the MATLAB
project's sample data (open field: Intan + video + DeepLabCut).

    python tools/smoke_all.py [output folder]

Opens all modules, synchronizes, imports behavior, edits a mask,
pre-processes ephys, runs an ETA, saves and reopens every file type, saves
and reloads a session, and exports a short marked video. Prints one line per
check and saves screenshots.
"""
from __future__ import annotations

import os
import sys
import tempfile
import traceback

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QApplication

SAMPLE = os.environ.get("KINESYNC_SAMPLE_DATA", r"E:\Matlab\Data_viewer\sample_data")
OF = os.path.join(SAMPLE, "20251003_open_field")
INTAN = os.path.join(OF, "LS355_251003_121457")
VIDEO = os.path.join(OF, "Basler_acA1920-155umMED__40118562__20251003_121343519.mp4")
DLC = os.path.join(OF, "Basler_acA1920-155umMED__40118562__20251003_121343519DLC_resnet50_OpenfieldFeb01shuffle1_1130000.csv")

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'OK  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="kinesync_")
    os.makedirs(out, exist_ok=True)
    shots = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "screenshots")
    os.makedirs(shots, exist_ok=True)
    pg.setConfigOptions(imageAxisOrder="row-major")
    app = QApplication.instance() or QApplication(sys.argv)

    from kinesync.__main__ import Launcher
    from kinesync.session import Session
    from kinesync.windows import bring_all_to_front, open_windows
    s = Session.instance()
    launcher = Launcher()
    launcher.show()
    ev = launcher.open_module("ephys")
    vv = launcher.open_module("video")
    pv = launcher.open_module("pose")
    bv = launcher.open_module("behav")
    app.processEvents()
    check("launcher stays open after opening modules", launcher.isVisible())
    names = [launcher.window_menu.actions()[i].text() for i in range(4)]
    check("Window menu lists the modules", names == ["Ephys", "Video", "Pose", "Behavior"], str(names))

    # ---- data ------------------------------------------------------------------------
    ev.chooser = lambda labels, prompt, multiple: list(range(len(labels))) if multiple else [0]
    ev.open_files(sorted(os.path.join(INTAN, f) for f in os.listdir(INTAN) if f.endswith(".rhd"))[:3])
    vv.open_video(VIDEO)
    pv.open_pose(DLC, quiet=True)
    app.processEvents()
    check("ephys, video, pose open", s.has("ephys") and s.has("video") and s.has("pose"))

    # synchronize (3 files = 3 min: pulses cover the first frames only)
    din = s.ephys.digital[0]
    n_pulses = din.rise.size
    ev.open_sync()
    dlg = ev.sync_dialog
    dlg.quiet = True
    text = f"0:{n_pulses - 1}"
    dlg.frames.setText(text)
    dlg._frames_edited(text)
    dlg.synchronize()
    check("synchronize", s.is_synced(), dlg.last_message[:90])
    check("synchronize window closed", ev.sync_dialog is None)

    # behavior: import nosetip from the Pose viewer, speed trace
    bv.quiet = True
    bv.import_pose(parts=["nosetip", "L_forepaw"])
    bv.trace_box.setCurrentIndex(2)
    app.processEvents()
    g = s.behav
    check("behavior imported, events current", g is not None and g.events_current(),
          f"{len(g.selected.events['rising'])} rising events")
    bv.event_list.setCurrentRow(bv.event_list.count() - 2)     # peak
    evs = s.current_events()
    check("events shared with other viewers", evs is not None and len(evs["t"]) > 0,
          f"{len(evs['t']) if evs else 0} peaks")
    x_ev, _ = pv.events["x"].getData()
    check("pose viewer draws the events", len(x_ev) == len(evs["t"]))

    # mask: a manual bad rule
    bv.open_mask()
    md = bv.mask_dialog
    md.quiet = True
    md.from_box.setValue(10)
    md.to_box.setValue(20)
    md.value_box.setCurrentText("Bad")
    md.add_rule()
    md.preview()
    check("mask preview", g.mask_temp is not None and not g.mask_temp[(g.t >= 10) & (g.t < 20)].any())
    md._import_behavior(0, "Speed")
    md.threshold.setValue(1.0)
    md.generate()
    app.processEvents()
    check("mask generated, events recalculated",
          bv.mask_dialog is None and not g.mask[(g.t >= 10) & (g.t < 20)].any() and g.events_current(),
          f"{int(g.mask.sum())} of {g.n_frames} frames in the mask")

    # ephys pre-processing
    ev.open_prep()
    pd = ev.prep_dialog
    pd.quiet = True
    pd.preview()
    check("pre-process preview", s.ephys.temp is not None and len(s.ephys.temp["t"]) > 0)
    pd.apply()
    app.processEvents()
    check("pre-process apply", s.ephys.types() == ["Raw", "Processed 1"] and s.ephys.selected_type == "Processed 1",
          f"{s.ephys.processed[0]['data'].shape}")

    # ETA
    bv.open_eta()
    ed = bv.eta_dialog
    ed.quiet = True
    ed.method.setCurrentIndex(1)       # global
    ed.run()
    check("ETA computed", len(g.eta) == 1 and np.isfinite(g.eta[0]["y"]).any(),
          getattr(ed, "last_message", "") or g.eta[0]["ephys_chan_name"] if g.eta else "")

    # window menu lists tool windows; bring all to top
    subs = [w.windowTitle() for _, w, sub in open_windows() if sub]
    check("tool windows listed", "Event-Triggered Average" in subs, ", ".join(subs))
    bring_all_to_front(launcher)
    app.processEvents()

    # ---- screenshots -------------------------------------------------------------------
    s.set_time(float(g.t[3000]))
    s.set_zoom(float(g.t[2500]), float(g.t[4000]))
    app.processEvents()
    for name, w in (("ephys", ev), ("video", vv), ("pose", pv), ("behav", bv), ("eta", ed), ("launcher", launcher)):
        print("  screenshot", name, flush=True)
        w.grab().save(os.path.join(shots, f"all_{name}.png"))

    # ---- < > buttons and figure saving ---------------------------------------------------
    def press(window, text):
        from PySide6.QtWidgets import QPushButton
        b = [b for b in window.findChildren(QPushButton) if b.text() == text][0]
        b.click()
        app.processEvents()

    a0, b0 = s.zoom
    press(bv, ">")
    a1, b1 = s.zoom
    check("> moves one zoom window forward", abs((a1 - a0) - (b0 - a0)) < 1e-6 and abs((b1 - a1) - (b0 - a0)) < 1e-6,
          f"{a0:.2f}-{b0:.2f} -> {a1:.2f}-{b1:.2f}")
    press(bv, "<")
    a2, b2 = s.zoom
    check("< moves it back", abs(a2 - a0) < 1e-6 and abs(b2 - b0) < 1e-6)
    for _ in range(3):
        press(ev, "<")
    lo = ev._data_range()[0]
    check("< stops at the start, keeping the width", abs(s.zoom[0] - lo) < 1e-6 and abs((s.zoom[1] - s.zoom[0]) - (b0 - a0)) < 1e-6)
    from kinesync.widgets import export_figure
    ev.digital_box.setCurrentIndex(1)
    app.processEvents()
    sizes = {}
    for ext in ("png", "jpg", "tif", "svg", "pdf"):
        for name, w in (("ephys", ev), ("eta", ed)):
            f = os.path.join(out, f"fig_{name}.{ext}")
            export_figure(w.plot, f)
            sizes[f"{name}.{ext}"] = os.path.getsize(f)
    check("figures saved in all formats", all(v > 1000 for v in sizes.values()),
          ", ".join(f"{k} {v // 1024} kB" for k, v in sizes.items()))
    svg = open(os.path.join(out, "fig_ephys.svg"), encoding="utf-8").read()
    check("SVG is vector (paths, not an image)", "<path" in svg or "<polyline" in svg)
    s.set_zoom(a0, b0)

    # ---- files -------------------------------------------------------------------------
    from kinesync.behav.data import read_behav
    from kinesync.ephys.files import file_contents
    from kinesync.pose.data import read_csv
    f_ephys = os.path.join(out, "ephys.h5")
    ev.save_ephys(f_ephys, ["Processed 1"], None)
    contents = file_contents(f_ephys)
    check("ephys file saved", [c[1] for c in contents] == ["Processed 1"], f"{contents[0][2]:.1f} MB")
    f_behav = os.path.join(out, "behav.h5")
    bv.save(f_behav, None)
    g2, rate = read_behav(f_behav)
    check("behavior file round trip", np.array_equal(g2.mask, g.mask) and len(g2.eta) == 1 and g2.names == g.names)
    f_pose = os.path.join(out, "pose.csv")
    pv.save_pose(f_pose, (float(g.t[100]), float(g.t[199])))
    p2 = read_csv(f_pose)
    check("pose csv (zoom window) round trip", p2.n_frames == 100 and p2.frame_index[0] == 100)

    # ---- video export (40 frames) --------------------------------------------------------
    vv.quiet = True
    f_vid = os.path.join(out, "marked.mp4")
    vv.save_video(f_vid, 70, (float(vv.t[3000]), float(vv.t[3039])))
    written, total, err = vv.last_export
    from kinesync.video.reader import VideoReader
    r = VideoReader(f_vid)
    check("marked video written", err is None and written == total == 40 and r.n_frames == 40,
          f"{written}/{total}, {err}")
    r.close()

    # ---- session ---------------------------------------------------------------------------
    from kinesync.session_io import read_session, restore_session, write_session
    f_ses = os.path.join(out, "session.h5")
    n_mask = int(g.mask.sum())
    sync_n = s.sync.video_anchor.size
    write_session(f_ses, ["ephys", "video", "pose", "behav"])
    warnings = restore_session(read_session(f_ses))
    app.processEvents()
    s2 = Session.instance()
    ok = (s2.has("ephys") and s2.has("video") and s2.has("pose") and s2.has("behav")
          and s2.ephys.types() == ["Raw", "Processed 1"] and s2.sync is not None
          and s2.sync.video_anchor.size == sync_n and int(s2.behav.mask.sum()) == n_mask
          and len(s2.behav.eta) == 1 and s2.behav.events_current())
    check("session save and load", ok, "; ".join(warnings))
    check("launcher still open after loading a session", launcher.isVisible())

    # ---- exit all -------------------------------------------------------------------------
    from kinesync.windows import exit_all
    exit_all(None, confirm=False)
    app.processEvents()
    check("Exit all closes everything", not s.windows and not launcher.isVisible())
    print(f"{sum(results)} of {len(results)} checks passed; files in {out}; screenshots in {shots}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
