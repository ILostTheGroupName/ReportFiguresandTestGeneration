%% check_realtime_feasibility.m
% Times individual positionEstimator calls to verify the decoder can
% return within the 20 ms bin window required for real-time online use.
%
% Methodology:
%   - Trains on 80% of trials, tests on the remaining 20%
%   - Times each estimator call in isolation using tic/toc
%   - Reports mean, median, max, and worst-case percentiles
%   - Flags whether ANY call exceeded the 20 ms deadline

clc;
script_dir = fileparts(mfilename('fullpath'));
cd(script_dir);

load(fullfile(script_dir, '..', 'monkeydata0.mat'));
n_total = size(trial, 1);
nDirs   = size(trial, 2);
BIN_MS  = 20;   % online bin window (ms) — the hard deadline

fprintf('Training on 80%% of data...\n');
rng(1);
ix          = randperm(n_total);
train_idx   = ix(1 : round(0.8*n_total));
test_idx    = ix(round(0.8*n_total)+1 : end);
trainingData = trial(train_idx, :);
testData     = trial(test_idx,  :);

t_train = tic;
modelParams = positionEstimatorTraining(trainingData);
fprintf('Training time: %.2f s\n\n', toc(t_train));

%% Time individual estimator calls
fprintf('Timing estimator calls...\n');
call_times = [];

for tr = 1:size(testData, 1)
    for direc = 1:nDirs
        td      = testData(tr, direc);
        T_trial = size(td.spikes, 2);
        times   = 320 : BIN_MS : T_trial;

        decodedHandPos = zeros(2, numel(times));
        mp   = modelParams;
        step = 0;

        for t = times
            step = step + 1;
            past.trialId        = td.trialId;
            past.spikes         = td.spikes(:, 1:t);
            past.decodedHandPos = decodedHandPos(:, 1:step-1);
            past.startHandPos   = td.handPos(1:2, 1);

            t0 = tic;
            [dx, dy, mp] = positionEstimator(past, mp);
            elapsed_ms = toc(t0) * 1000;

            decodedHandPos(:, step) = [dx; dy];
            call_times(end+1) = elapsed_ms; %#ok<SAGROW>
        end
    end
end

%% Report
n_calls  = numel(call_times);
deadline = BIN_MS;
n_missed = sum(call_times > deadline);

fprintf('\n--- Real-time feasibility report ---\n');
fprintf('  Bin window (deadline) : %d ms\n',       deadline);
fprintf('  Total estimator calls : %d\n',           n_calls);
fprintf('  Mean call time        : %.3f ms\n',      mean(call_times));
fprintf('  Median call time      : %.3f ms\n',      median(call_times));
fprintf('  95th percentile       : %.3f ms\n',      prctile(call_times, 95));
fprintf('  99th percentile       : %.3f ms\n',      prctile(call_times, 99));
fprintf('  Max call time         : %.3f ms\n',      max(call_times));
fprintf('  Calls exceeding %d ms : %d / %d  (%.2f%%)\n', ...
        deadline, n_missed, n_calls, 100*n_missed/n_calls);

if n_missed == 0
    fprintf('\n  FEASIBLE — all calls completed within the %d ms window.\n', deadline);
else
    fprintf('\n  WARNING — %d calls exceeded the %d ms deadline.\n', n_missed, deadline);
end

%% Distribution plot
figure('Color','w','Position',[100 100 500 300]);
histogram(call_times, 50, 'FaceColor',[0.12 0.47 0.71], 'EdgeColor','none');
xline(deadline, '--r', sprintf('%d ms deadline', deadline), ...
      'LineWidth', 1.5, 'FontSize', 10);
xlabel('Estimator call time (ms)');
ylabel('Count');
title('Per-call execution time distribution');
grid on; box off;
exportgraphics(gcf, fullfile(script_dir, 'realtime_timing.pdf'), 'ContentType','vector');
fprintf('Plot saved to realtime_timing.pdf\n');
