# Comparison with the MATLAB version

These scripts check that the Python port gives the same numbers as MATLAB
KineSync on the sample data (`E:\Matlab\Data_viewer\sample_data`). They need
MATLAB R2023a with the MATLAB KineSync on its path (the scripts add
`E:\Matlab\Data_viewer`).

1. In MATLAB, write the reference results (to `tempdir\kinesync_parity\` unless
   you set `out` first):

   ```matlab
   run('E:\Matlab\KineSync_python\tools\matlab_parity\pose_fix_reference.m')
   run('E:\Matlab\KineSync_python\tools\matlab_parity\analysis_reference.m')
   ```

2. Compare (pass the same folder):

   ```
   .venv\Scripts\python tools\matlab_parity\pose_fix_compare.py %TEMP%\kinesync_parity
   .venv\Scripts\python tools\matlab_parity\analysis_compare.py %TEMP%\kinesync_parity
   ```

| Script | Compares |
|---|---|
| `pose_fix_*` | Pose Fix on three body parts: automatic threshold and seed width, segments, conflicts, fixed traces, likelihood, and the result after a user edit |
| `analysis_*` | Speed, all event types on x and speed with a mask, the resting-speed threshold, ephys pre-processing (filter, filtfilt, rectify, smooth, down-sample), ETA with no / global control |

Both found no differences (agreement to about 1e-12) when the port was made.
Random controls (dither, random time, ISI shuffle) cannot match draw for draw.
