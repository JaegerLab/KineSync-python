% Reference results for the Python port: behavior events, rest threshold,
% ephys pre-processing and ETA (deterministic controls).
addpath('E:\Matlab\Data_viewer');
% set `out` (folder ending in \) before running; results go there
if ~exist('out', 'var'), out = [tempdir 'kinesync_parity' filesep]; end
if ~isfolder(out), mkdir(out); end
warning('off', 'all');
f = 'E:\Matlab\Data_viewer\sample_data\20251003_open_field\Basler_acA1920-155umMED__40118562__20251003_121343519DLC_resnet50_OpenfieldFeb01shuffle1_1130000.csv';
T = Pose.read_csv(f);
fps = 150; res = 30;
fid = fopen([out 'b_scalars.txt'], 'w');
for p = {'nosetip', 'L_forepaw'}
    x = T.([p{1} '_x']); y = T.([p{1} '_y']);
    sp = Behav.smooth_speed(x, y, 3) * fps / res;
    mask = true(size(x)); mask(20001:25000) = false;
    [nz, info] = Behav.auto_rest_threshold(sp, fps);
    fprintf(fid, '%s %.17g %s\n', p{1}, nz, info.status);
    writematrix(sp, [out 'b_speed_' p{1} '.csv']);
    for tr = {'x', 'speed'}
        if strcmp(tr{1}, 'x'), v = x / res; else, v = sp; end
        thr = mean(v, 'omitnan');
        e = Behav.detect_events(v, mask, thr, round(0.2 * fps), nz);
        for k = {'rising','falling','onset','offset','peak','valley','masked'}
            writematrix(e.(k{1})(:) - 1, [out sprintf('b_%s_%s_%s.csv', p{1}, tr{1}, k{1})]);
        end
    end
end
fclose(fid);

% ephys pre-processing on a fixed signal
rng(1);
N = 200000; fs = 20000; t = (0:N-1)' / fs;
sig = randn(N, 1) * 50 + 200 * sin(2*pi*3*t) .* (rand(N,1) > 0.5);
writematrix(sig, [out 'e_sig.csv']);
P = {struct('FilterType','highpass','HighPassFreq',500,'FiltFilt',false,'Rectify',true,'DownSampleRate',200), ...
     struct('FilterType','bandpass','HighPassFreq',300,'LowPassFreq',3000,'FiltFilt',true,'Rectify',true,'SmoothWindow',250), ...
     struct('FilterType','lowpass','LowPassFreq',100,'FiltFilt',false,'Rectify',false,'SmoothWindow',40,'DownSampleRate',1000)};
for k = 1:numel(P)
    [nd, nt] = Ephys.ephys_prep(sig, t, P{k}, fs);
    writematrix([nt nd], [out sprintf('e_prep%d.csv', k)]);
end
[nd, nt] = Ephys.ephys_prep(sig, t, P{1}, fs);
ev = sort(rand(300, 1) * 9 + 0.5);
writematrix(ev, [out 'e_events.csv']);
for m = {'none', 'global'}
    r = Behav.eta(nd, nt, ev, 'maxLag', 0.5, 'method', m{1});
    writematrix([r.t r.y r.randomMean r.randomStd r.sampleCount], [out 'e_eta_' m{1} '.csv']);
end
