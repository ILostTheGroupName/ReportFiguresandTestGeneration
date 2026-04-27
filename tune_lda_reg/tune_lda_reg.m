%% tune_lda_reg.m
% Sweeps LDA Tikhonov regularisation strength using repeated k-fold CV.
% lda_reg shrinks the within-class scatter matrix toward a scaled identity:
%   Sw_reg = (1 - lda_reg)*Sw + lda_reg*(trace(Sw)/p)*I
% lda_reg=0 -> no regularisation (pure LDA, may be singular)
% lda_reg=1 -> full identity (Euclidean distance, ignores covariance)
% Run from anywhere — paths resolve relative to this script.

clc;
script_dir = fileparts(mfilename('fullpath'));
load(fullfile(script_dir, '..', 'monkeydata0.mat'));

K        = 5;
N_REPEAT = 3;   % 15 folds total: stable enough to trust the minimum
n_total  = size(trial, 1);

reg_vals = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0];
n_vals   = numel(reg_vals);
n_folds  = K * N_REPEAT;
rmse_all = zeros(n_folds, n_vals);

orig_dir = pwd;
cd(script_dir);

for r = 1:N_REPEAT
    fprintf('\n=== Repetition %d / %d ===\n', r, N_REPEAT);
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

        for i = 1:n_vals
            opts_override.lda_reg = reg_vals(i);
            modelParams = positionEstimatorTraining(trainingData, opts_override);
            rmse_all(fold_idx, i) = eval_decoder(@positionEstimator, testData, modelParams);
        end
        fprintf('    RMSE range: [%.2f, %.2f] mm across %d values\n', ...
                min(rmse_all(fold_idx,:)), max(rmse_all(fold_idx,:)), n_vals);
    end
end

cd(orig_dir);

%% Aggregate: per-repetition means then overall mean±std
rep_rmse = mean(reshape(rmse_all, K, N_REPEAT, n_vals), 1);
rep_rmse = squeeze(rep_rmse);   % [N_REPEAT x n_vals]

mu_rmse  = mean(rep_rmse, 1);
sd_rmse  = std(rep_rmse, 0, 1);

[best_rmse, best_i] = min(mu_rmse);
default_idx = find(reg_vals == 0.3);

fprintf('\n%-10s  %s\n', 'lda_reg', 'mean RMSE ± std (mm)');
fprintf('%s\n', repmat('-', 1, 38));
for i = 1:n_vals
    is_best = (i == best_i);
    is_def  = (i == default_idx);
    if is_best && is_def,      marker = '  <- best  [default]';
    elseif is_best,            marker = '  <- best';
    elseif is_def,             marker = '  [default]';
    else,                      marker = '';
    end
    fprintf('%-10.2f  %.3f ± %.3f%s\n', reg_vals(i), mu_rmse(i), sd_rmse(i), marker);
end
fprintf('\nBest lda_reg=%.2f  (%.3f ± %.3f mm)\n', ...
        reg_vals(best_i), best_rmse, sd_rmse(best_i));

%% Paired t-test: best vs default (if different)
if best_i ~= default_idx
    [~, p] = ttest(rep_rmse(:, best_i), rep_rmse(:, default_idx));
    fprintf('t-test best vs default (lda_reg=0.3): p=%.3f\n', p);
end

%% Plot mean ± std ribbon
figure('Color','w','Position',[100 100 540 320]);
fill([reg_vals, fliplr(reg_vals)], ...
     [mu_rmse + sd_rmse, fliplr(mu_rmse - sd_rmse)], ...
     [0.7 0.85 1], 'EdgeColor','none', 'FaceAlpha', 0.6);
hold on;
plot(reg_vals, mu_rmse, 'o-', 'LineWidth', 1.8, 'MarkerFaceColor','auto', ...
     'Color', [0.1 0.4 0.8]);
xline(reg_vals(best_i), '--r', sprintf('best=%.2f', reg_vals(best_i)), ...
      'LabelVerticalAlignment','bottom');
xline(0.3, ':k', 'default=0.3', 'LabelVerticalAlignment','top');
xlabel('lda\_reg');
ylabel('RMSE (mm)');
title(sprintf('LDA Tikhonov \\lambda sweep  (%d\\times%d-fold CV)', N_REPEAT, K));
legend('± 1 std (across reps)', 'mean RMSE', 'Location','best');
grid on; box off;


%% ── LOCAL HELPER ─────────────────────────────────────────────────────────
function [overall_rmse, dir_rmse] = eval_decoder(estimator_fn, testData, modelParams)
[nBlocks, nDirs] = size(testData);
dir_mse = zeros(nDirs, 1);
dir_n   = zeros(nDirs, 1);

for tr = 1:nBlocks
    for direc = 1:nDirs
        times          = 320:20:size(testData(tr,direc).spikes, 2);
        decodedHandPos = zeros(2, numel(times));
        mp             = modelParams;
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
