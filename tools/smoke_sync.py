"""End-to-end check of synchronization with the real windows.

    python tools/smoke_sync.py <ephys folder> <video file> [frame list] [channel name]

Opens both viewers, synchronizes with the given frame list (default 0:end;
the channel defaults to the one whose pulse count is closest to the frame
count), then checks that time and frames follow each other between the
windows. Screenshots go to screenshots/.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QApplication

from kinesync.__main__ import Launcher
from kinesync.session import Session
from kinesync.timing import time_to_frame


def main():
    folder, video = sys.argv[1], sys.argv[2]
    frames_text = sys.argv[3] if len(sys.argv) > 3 else "0:end"
    channel = sys.argv[4] if len(sys.argv) > 4 else None
    pg.setConfigOptions(imageAxisOrder="row-major")
    app = QApplication.instance() or QApplication(sys.argv)
    s = Session.instance()
    launcher = Launcher()
    ev = launcher.open_module("ephys")
    vv = launcher.open_module("video")
    ev.resize(1100, 500)
    vv.resize(600, 650)
    # first record node and stream, all recordings (no dialogs)
    ev.chooser = lambda labels, prompt, multiple: list(range(len(labels))) if multiple else [0]
    ev.open_folder(folder)
    vv.open_video(video)
    app.processEvents()

    n = s.video.n_frames
    digital = s.ephys.digital
    if channel is None:
        k = int(np.argmin([abs(d.rise.size - n) for d in digital]))
    else:
        k = [d.name for d in digital].index(channel)
    print(f"video: {n} frames @ {s.video.fps:g} fps; ephys {s.ephys.duration:.2f} s")
    print(f"channel {digital[k].name}: {digital[k].rise.size} rising edges")

    ev.digital_box.setCurrentIndex(k + 1)
    ev.open_sync()
    dlg = ev.sync_dialog
    dlg.quiet = True
    dlg.channel.setCurrentIndex(k)
    dlg.frames.setText(frames_text)
    dlg._frames_edited(frames_text)
    print("dialog:", dlg.event_count.text(), "|", dlg.frame_count.text())
    dlg.synchronize()
    print("sync:", dlg.last_message or "(not synchronized)")
    if not s.is_synced():
        return 1

    ft = s.frame_times(n)
    ok = True
    # 1) ephys time -> video frame nearest it
    for t in (ft[100] + 0.0004, float(np.median(ft)), ft[-50] - 0.0004):
        s.set_time(t)
        app.processEvents()
        want = time_to_frame(ft, t)
        good = vv.frame_idx == want and abs(ev.timeline.value() - ft[want]) < 1e-9
        ok &= good
        print(f"time {t:.4f} s -> video frame {vv.frame_idx} (expect {want}), "
              f"time line {ev.timeline.value():.4f} s {'OK' if good else 'FAIL'}")
    # 2) video step -> ephys time line moves by one frame interval
    before = ev.timeline.value()
    vv._step_clicked(1)
    app.processEvents()
    d = ev.timeline.value() - before
    good = abs(d - (ft[vv.frame_idx] - ft[vv.frame_idx - 1])) < 1e-9
    ok &= good
    print(f"video '>' -> time line moved {1e3 * d:.3f} ms {'OK' if good else 'FAIL'}")
    # 3) the time line sits on a camera pulse (all-frames sync): anchor exact
    anchors = dict(zip(s.sync.video_anchor.tolist(), s.sync.ephys_anchor.tolist()))
    if vv.frame_idx in anchors:
        good = abs(anchors[vv.frame_idx] - ev.timeline.value()) < 1e-9
        ok &= good
        print(f"frame {vv.frame_idx} time = its TTL time: {'OK' if good else 'FAIL'}")

    # screenshots around the current time
    t = ev.timeline.value()
    s.set_zoom(t - 0.05, t + 0.05)
    app.processEvents()
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "screenshots")
    os.makedirs(out, exist_ok=True)
    tag = os.path.basename(folder.rstrip("\\/"))
    ev.grab().save(os.path.join(out, f"{tag}_ephys.png"))
    vv.grab().save(os.path.join(out, f"{tag}_video.png"))
    print("screenshots in", out)
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    launcher.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
