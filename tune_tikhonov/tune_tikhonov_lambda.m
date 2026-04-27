%% tune_tikhonov_lambda.m
% Sweeps PCR Tikhonov regularisation multiplier using repeated k-fold CV.
% Lambda per direction/bin = tikho_mult * trace(pca_pr*pca_pr') / nPC
% tikho_mult=0 -> lambda~1e-8 (effectively no regularisation, pure OLS).
% Run from anywhere — paths resolve relative to this script.

clc;
script_dir = fileparts(mfilename('fullpath'));
load(fullfile(script_dir, '..', 'monkeydata0.mat'));

K        = 5;
N_REPEAT = 3;   % 15 folds total: enough to stabilise the curve, fast to run
n_total  = size(trial, 1);

% 0 = no regularisation; default = 0.005
mult_vals  = [0, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0];
n_vals     = numel(mult_vals);
n_folds    = K * N_REPEAT;
rmse_all   = zeros(n_folds, n_vals);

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
            opts_override.tikho_mult = mult_vals(i);
            modelParams = positionEstimatorTraining(trainingData, opts_override);
            rmse_all(fold_idx, i) = eval_decoder(@positionEstimator, testData, modelParams);
        end
        fprintf('    RMSE range: [%.2f, %.2f] mm across %d values\n', ...
                min(rmse_all(fold_idx,:)), max(rmse_all(fold_idx,:)), n_vals);
    end
end

cd(orig_dir);

%% Aggregate: per-repetition means (independent units) then overall mean±std
rep_rmse = mean(reshape(rmse_all, K, N_REPEAT, n_vals), 1);  % [1 x N_REPEAT x n_vals]
rep_rmse = squeeze(rep_rmse);                                  % [N_REPEAT x n_vals]

mu_rmse  = mean(rep_rmse, 1);   % [1 x n_vals]
sd_rmse  = std(rep_rmse, 0, 1);

[best_rmse, best_i] = min(mu_rmse);
default_idx = find(mult_vals == 0.005);

fprintf('\n%-12s  %s\n', 'tikho_mult', 'mean RMSE ± std (mm)');
fprintf('%s\n', repmat('-', 1, 38));
for i = 1:n_vals
    is_best = (i == best_i);
    is_def  = (i == default_idx);
    if is_best && is_def,      marker = '  <- best  [default]';
    elseif is_best,            marker = '  <- best';
    elseif is_def,             marker = '  [default]';
    else,                      marker = '';
    end
    fprintf('%-12.4f  %.3f ± %.3f%s\n', mult_vals(i), mu_rmse(i), sd_rmse(i), marker);
end
fprintf('\nBest tikho_mult=%.4f  (%.3f ± %.3f mm)\n', ...
        mult_vals(best_i), best_rmse, sd_rmse(best_i));

%% Plot mean ± std ribbon
x_plot = mult_vals;
x_plot(x_plot == 0) = 1e-5;

figure('Color','w','Position',[100 100 580 340]);
fill([x_plot, fliplr(x_plot)], ...
     [mu_rmse + sd_rmse, fliplr(mu_rmse - sd_rmse)], ...
     [0.7 0.85 1], 'EdgeColor','none', 'FaceAlpha', 0.6);
hold on;
semilogx(x_plot, mu_rmse, 'o-', 'LineWidth', 1.8, 'MarkerFaceColor','auto', ...
         'Color', [0.1 0.4 0.8]);
xline(x_plot(best_i),   '--r', sprintf('best=%.4f', mult_vals(best_i)), ...
      'LabelVerticalAlignment','bottom');
xline(0.005, ':k', 'default=0.005', 'LabelVerticalAlignment','top');
xlabel('tikho\_mult (log scale)');
ylabel('RMSE (mm)');
title(sprintf('Tikhonov \\lambda sweep  (%d×%d-fold CV)', N_REPEAT, K));
xticks(x_plot);
xticklabels({'0 (OLS)','5e-4','1e-3','5e-3','0.01','0.05','0.1','0.5','1.0'});
xtickangle(30);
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
