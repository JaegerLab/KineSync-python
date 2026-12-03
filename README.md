# KineSync (Python)

Stand-alone Python version of KineSync: align electrophysiology (EMG, LFP),
video and markerless pose tracking recorded during behavior on one clock,
detect events from body-part trajectories, and compute event-triggered
averages of the ephys signal. The analyses give the same numbers as the
MATLAB version (see `tools/matlab_parity`).

## Start

Double-click `KineSync.bat`, or from this folder:

```
.venv\Scripts\python -m kinesync [start folder]
```

The launcher has four buttons: **Video**, **Ephys**, **Pose**, **Behavior**. It
stays open while you work.

## Set up on a new computer

```
python -m venv .venv
.venv\Scripts\python -m pip install -e .[test]
```

Libraries: PySide6 (windows), pyqtgraph (fast plots), PyAV (frame-accurate
video), neo (Intan files), numpy, scipy, h5py.

## Windows and menus

Every window has the same menus. **File**: the window's own items (Open, Save,
…), Load session, Save session, Close (Ctrl+W), Exit all. **Window**: Ephys
(Ctrl+E), Video (Ctrl+I), Pose (Ctrl+P), Behavior (Ctrl+B), with open tool
windows listed under their module; Open All (Ctrl+A); Bring All to Top (Ctrl+T),
which raises the module and tool windows, not the launcher. Windows reopen
where they were last closed. Closing a window that holds data asks first.

All windows share one cursor time and one zoom window: clicking a plot, typing
a time or frame, dragging the video slider or zooming moves all of them.
Behavior events appear as magenta circles in every window.

Buttons under the Ephys, Pose and Behavior plots:

| Button | Action |
|---|---|
| < / > | Move back / forward by one zoom window (stops at the ends of the data) |
| + / − | Halve / double the zoom window around the cursor |
| Full | Show everything and reset the vertical axis |
| 💾 | Save the figure as shown: PNG, JPG, TIF (2× screen resolution), or SVG / PDF (vector) |

The mouse also pans (drag) and zooms (wheel) the plots. The ETA window has 💾 too.

## A typical analysis

1. **Ephys:** `File > Open folder` (Intan `.rhd/.rhs` files or an Open Ephys
   Binary recording) or `File > Open File` (Intan files, or a KineSync ephys
   `.h5`). The digital channel menu draws a TTL line and shows its pulse count,
   width and rate. **Load Channel Map** (below the channel list) names the
   channels from a csv (one row per channel, or two for differential
   recordings); the menu next to it sorts them by a column, and **Sort by:**
   restores the recording order.
2. **Preprocess** (optional): filter (4th-order Butterworth high / low / band
   pass / band stop, optionally zero-phase), rectify, smooth, down-sample.
   **Preview** one channel (orange), then **Apply & Close**: the result is
   *Processed 1* in the data-type list. ✕ deletes the selected type.
3. **Video:** `File > Open`. **Pose:** `File > Open` (DeepLabCut csv/h5, SLEAP
   csv export, `markerpos` .mat).
4. **Synchronize** (Ephys): choose the camera TTL channel and the frame list,
   one frame per pulse. Frames are numbered from **0**:

   | Frame list | Use |
   |---|---|
   | `0:end` | one pulse per frame |
   | `0, end` | first and last frame only |
   | `nan 0:end` | the first pulse has no frame |
   | `0:end nan(6)` | the last 6 pulses have no frame |
   | `0:1999 nan(5) 2000:end` | 5 pulses without a frame in the middle |
   | `0:end-4` | the last 4 frames have no pulse |

   Each frame with a pulse gets exactly that pulse's time; others are
   interpolated (or extrapolated with the fitted rate). The window closes on
   success.
5. **Pose Fix** corrects tracking errors of the selected body part
   (automatic jump threshold and seed width, propagation from seeds, pchip
   interpolation). After **Preview**:

   | Action | Effect |
   |---|---|
   | Ctrl+click a trace (Pose) | Add a jump here, or remove the nearest one |
   | Shift+click a trace (Pose) | Confirm or reject the segment |
   | Drag the cyan + (Video) | Move the tracked point on this frame |
   | Drag the green o (Video) | Move the corrected point |
   | Ctrl+click / Shift+click (Video) | Add / remove the corrected point |

   **Save As** adds the corrected trace as a new body part.
6. **Behavior:** `File > Import Pose` (from the Pose window, or a pose file),
   choose body parts. Set the resolution (px/cm), the trace (X, Y, Speed) and a
   threshold. Event types: rising, falling, peak, valley, and for speed also
   onset and offset (near-zero speed, estimated automatically unless typed).
   If the body parts came from the Pose window, later pose edits ask whether to
   update them.
7. **Edit Mask** excludes periods: threshold any trace (from Behavior, Pose, an
   Ephys digital channel, or a csv / npy / mat file), and add manual time rules
   (applied top to bottom). **Preview** colours the Behavior trace; **Generate
   Mask** applies it.
8. **Event Triggered Avg**: the selected ephys type and channel around the
   selected events, against a null control (dither, random time, ISI
   shuffle, global SEM, or none), ±3 SD band, optional z-score. Runs are kept
   in a list with the behavior data.
9. `File > Save session` keeps everything.

## Files

| Window | Save writes | Open reads |
|---|---|---|
| Ephys | KineSync ephys `.h5`: chosen data types, channels, digital channels, channel map, synchronization | Intan, Open Ephys, KineSync ephys `.h5` |
| Video | `.mp4` (H.264) with the pose marker and event circles drawn in | `.mp4`, `.avi`, `.mov`, `.mkv` |
| Pose | DeepLabCut `.csv` (keeps the frame numbers) | DeepLabCut csv/h5, `.mat` |
| Behavior | KineSync behavior `.h5`: body parts, thresholds, mask and its settings, ETA runs | KineSync behavior `.h5` |
| Session | KineSync session `.h5`: the chosen modules with their data and window positions, frame rate, time, zoom | — |

Each Save can write the full length or only the current zoom window, and never
overwrites the file the data came from. A session does not copy raw ephys
data: it reads the recording files again when loaded (processed types are
saved in the session).

## Command-line helpers

`kinesync.timing.convert_time` (any clock to another with matched anchors),
`kinesync.tools.bpod_camera_ttl` (camera pulses rebuilt from a Bpod session),
`kinesync.tools.rotary_speed` (rotary encoder to angular speed), and the
analysis functions (`kinesync.pose.fix.pose_fix`, `kinesync.behav.events.detect_events`,
`kinesync.behav.eta.eta`, `kinesync.ephys.prep.ephys_prep`) work without the windows.

## Conventions

- Frames are 0-based. Without synchronization, frame *i* is at *i* / frame rate.
- Frame rate: typed in > synchronization > video file > 1 Hz.
- Arrays are samples × channels; times are seconds.

## Tests

```
.venv\Scripts\python -m pytest
.venv\Scripts\python tools\smoke_all.py [output folder]
.venv\Scripts\python tools\smoke_sync.py <ephys folder> <video> [frame list]
```

`test_readers.py` and the smoke scripts use the MATLAB project's sample data
(`E:\Matlab\Data_viewer\sample_data`, or set `KINESYNC_SAMPLE_DATA`).
`smoke_all.py` drives every window end to end (21 checks) and saves screenshots
in `screenshots/`. `tools/matlab_parity` compares the results with MATLAB.
