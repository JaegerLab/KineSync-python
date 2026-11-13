% Pose Fix reference results from MATLAB, for the Python port.
addpath('E:\Matlab\Data_viewer');
f = 'E:\Matlab\Data_viewer\sample_data\20251003_open_field\Basler_acA1920-155umMED__40118562__20251003_121343519DLC_resnet50_OpenfieldFeb01shuffle1_1130000.csv';
T = Pose.read_csv(f);
% set `out` (folder ending in \) before running; results go there
if ~exist('out', 'var'), out = [tempdir 'kinesync_parity' filesep]; end
if ~isfolder(out), mkdir(out); end
warning('off', 'all');
for p = {'L_forepaw', 'nosetip', 'tail_end'}
    x = T.([p{1} '_x']); y = T.([p{1} '_y']);
    thr = Pose.auto_jump_threshold(x, y);
    w = Pose.auto_window_width(x, y, thr);
    tic; [xf, yf, mask, seg] = Pose.pose_fix(x, y, thr, w); el = toc;
    lik = Pose.seg_likelihood(seg);
    % one user edit: reject the segment holding frame 5000 (1-based 5001)
    k = find(seg.start <= 5001 & seg.stop >= 5001, 1);
    if seg.flag(k) > 0, seg.flag(k) = -3; else, seg.flag(k) = 2; end
    seg.isNew(k) = true;
    [xf2, ~, mask2] = Pose.pose_fix(x, y, [], [], seg);
    writematrix([xf yf mask lik xf2 mask2], [out 'ml_' p{1} '.csv']);
    fid = fopen([out 'ml_' p{1} '.txt'], 'w');
    fprintf(fid, '%.17g %.17g %d %d %.3f', thr, w, numel(seg.start), sum(seg.conflict), el);
    fclose(fid);
end
