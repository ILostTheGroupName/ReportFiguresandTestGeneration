%% run_smoothing_comparison.m
% Evaluates three spike-smoothing variants using repeated k-fold CV:
%   none     — raw binned rates (no temporal filter)
%   ema      — causal EMA, alpha=0.35 (submitted decoder, unchanged)
%   gaussian — causal one-sided Gaussian, sigma=1.5 bins
%
% Reports mean RMSE ± std and mean inference time per trial as a table.
% Run from project root:  >> cd smoothing_comparison; run_smoothing_comparison

clc;
script_dir = fileparts(mfilename('fullpath'));
load(fullfile(script_dir, '..', 'monkeydata0.mat'));

K        = 5;
N_REPEAT = 10;  % pre-specified; gives n=10 independent paired observations for t-test
n_total  = size(trial, 1);
variants = {'none', 'ema', 'gaussian'};
n_var    = numel(variants);

n_folds  = K * N_REPEAT;
rmse_all = zeros(n_folds, n_var);
time_all = zeros(n_folds, n_var);   % seconds per trial-direction pair

orig_dir = script_dir;

for r = 1:N_REPEAT
    fprintf('\n======= Repetition %d / %d =======\n', r, N_REPEAT);
    rng(r);
    ix = randperm(n_total);

    fold_id = zeros(n_total, 1);
    for f = 1:K
        fold_id(f:K:n_total) = f;
    end

    for f = 1:K
        fold_idx     = (r-1)*K + f;
        test_blocks  = ix(fold_id == f);
        train_blocks = ix(fold_id ~= f);
        trainingData = trial(train_blocks, :);
        testData     = trial(test_blocks,  :);

        fprintf('  Fold %d/%d  (train=%d, test=%d)\n', f, K, ...
                numel(train_blocks), numel(test_blocks));

        for v = 1:n_var
            vname = variants{v};
            cd(fullfile(orig_dir, vname));

            % Train
            modelParams = positionEstimatorTraining(trainingData);

            % Evaluate + time
            t_start = tic;
            [rmse_all(fold_idx, v), ~] = eval_decoder(@positionEstimator, testData, modelParams);
            elapsed = toc(t_start);

            n_trials_test = numel(test_blocks) * size(testData, 2);
            time_all(fold_idx, v) = elapsed / n_trials_test;

            cd(orig_dir);
            fprintf('    %-10s  RMSE=%.2f mm  %.3f s/trial\n', ...
                    vname, rmse_all(fold_idx,v), time_all(fold_idx,v));
        end
    end
end

%% Summary table
% Per-repetition means are the correct unit of analysis — K folds within
% the same repetition share training data and are therefore correlated.
% N_REPEAT repetitions use independent shuffles, so rep-level means are
% genuinely independent observations.
rep_rmse = mean(reshape(rmse_all, K, N_REPEAT, n_var), 1);  % [1 x N_REPEAT x n_var]
rep_rmse = squeeze(rep_rmse);                                % [N_REPEAT x n_var]
rep_time = mean(reshape(time_all, K, N_REPEAT, n_var), 1);
rep_time = squeeze(rep_time);

fprintf('\n\n');
fprintf('%-12s  %16s  %16s\n', 'Variant', 'RMSE (mm)', 'Time (s/trial)');
fprintf('%s\n', repmat('-', 1, 50));
for v = 1:n_var
    mu_r = mean(rep_rmse(:,v));
    sd_r = std(rep_rmse(:,v));
    mu_t = mean(rep_time(:,v));
    sd_t = std(rep_time(:,v));
    fprintf('%-12s  %6.2f ± %5.2f     %6.4f ± %6.4f\n', ...
            variants{v}, mu_r, sd_r, mu_t, sd_t);
end
fprintf('(± values are std across %d independent repetitions)\n', N_REPEAT);

%% Paired tests vs EMA — using per-repetition means (n=N_REPEAT independent pairs)
ema_idx = find(strcmp(variants, 'ema'));
fprintf('\n--- Pairwise comparisons vs EMA (n=%d independent repetitions) ---\n', N_REPEAT);
for v = 1:n_var
    if v == ema_idx, continue; end
    diffs      = rep_rmse(:,v) - rep_rmse(:,ema_idx);  % EMA wins when positive
    n_wins_ema = sum(diffs > 0);
    p_sign = 2 * binocdf(min(n_wins_ema, N_REPEAT-n_wins_ema), N_REPEAT, 0.5);
    [~, p_t]   = ttest(diffs);
    fprintf('%-10s vs EMA:  EMA wins %d/%d reps  (sign p=%.3f, t-test p=%.3f)\n', ...
            variants{v}, n_wins_ema, N_REPEAT, p_sign, p_t);
end


%% ── LOCAL HELPER ─────────────────────────────────────────────────────────
function [overall_rmse, dir_rmse] = eval_decoder(estimator_fn, testData, modelParams)
[nBlocks, nDirs] = size(testData);
dir_mse = zeros(nDirs, 1);
dir_n   = zeros(nDirs, 1);

for tr = 1:nBlocks
    for direc = 1:nDirs
        times          = 320:20:size(testData(tr,direc).spikes, 2);
        decodedHandPos = zeros(2, numel(times));
        mp             = modelParams;   % reset per trial
        step           = 0;
        for t = times
            step = step + 1;
            past.trialId        = testData(tr,direc).trialId;
            past.spikes         = testData(tr,direc).spikes(:, 1:t);
            past.decodedHandPos = decodedHandPos(:, 1:step-1);
            past.startHandPos   = testData(tr,direc).handPos(1:2, 1);

            [dx, dy, mp] = estimator_fn(past, mp);
            decodedHandPos(:, step) = [dx; dy];

            actual = testData(tr,direc).handPos(1:2, t);
            dir_mse(direc) = dir_mse(direc) + norm(actual - [dx; dy])^2;
            dir_n(direc)   = dir_n(direc) + 1;
        end
    end
end

dir_rmse     = sqrt(dir_mse ./ max(dir_n, 1));
overall_rmse = sqrt(sum(dir_mse) / sum(dir_n));
end
