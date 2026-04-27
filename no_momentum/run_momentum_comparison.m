%% run_momentum_comparison.m
% Repeated k-fold CV comparing decoding with vs without the 3-step direction
% momentum buffer.  Training is SHARED per fold — both estimators see the
% same model parameters, so any RMSE difference is attributable only to
% the momentum buffer.
%
% Variants:
%   momentum_on  — mode of last 3 classifier predictions gates direction
%   momentum_off — raw classifier output used directly (no buffering)
%
% Results saved to momentum_cv_results.mat.
% Run from the no_momentum/ folder:  >> run_momentum_comparison

clc;
script_dir = fileparts(mfilename('fullpath'));
load(fullfile(script_dir, '..', 'monkeydata0.mat'));

K        = 5;
N_REPEAT = 5;
n_total  = size(trial, 1);
variants = {'momentum_on', 'momentum_off'};
n_var    = numel(variants);

n_folds  = K * N_REPEAT;
rmse_all = zeros(n_folds, n_var);

orig_dir = script_dir;

for r = 1:N_REPEAT
    fprintf('\n======= Repetition %d / %d =======\n', r, N_REPEAT);
    rng(r);
    ix = randperm(n_total);

    % Assign fold labels (interleaved to spread trial blocks evenly)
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

        % Train once per fold — shared across both estimator variants
        cd(orig_dir);
        modelParams = positionEstimatorTraining(trainingData);

        % Evaluate each estimator variant
        for v = 1:n_var
            cd(fullfile(orig_dir, variants{v}));
            rmse_all(fold_idx, v) = eval_decoder(@positionEstimator, testData, modelParams);
            cd(orig_dir);
            fprintf('    %-14s  RMSE = %.2f mm\n', variants{v}, rmse_all(fold_idx, v));
        end
    end
end

cd(orig_dir);

%% Save
save(fullfile(script_dir, 'momentum_cv_results.mat'), 'rmse_all', 'variants', 'K', 'N_REPEAT');
fprintf('\nResults saved to momentum_cv_results.mat\n');

%% Summary — per-repetition means are the independent unit of analysis
rep_rmse = squeeze(mean(reshape(rmse_all, K, N_REPEAT, n_var), 1));  % [N_REPEAT x n_var]

fprintf('\n%-16s  %16s\n', 'Variant', 'RMSE mean ± std (mm)');
fprintf('%s\n', repmat('-', 1, 36));
for v = 1:n_var
    fprintf('%-16s  %.2f ± %.2f\n', variants{v}, mean(rep_rmse(:,v)), std(rep_rmse(:,v)));
end
fprintf('(± std across n=%d independent repetitions)\n', N_REPEAT);

%% Paired test: momentum_on vs momentum_off
on_idx  = find(strcmp(variants, 'momentum_on'));
off_idx = find(strcmp(variants, 'momentum_off'));
diffs   = rep_rmse(:, off_idx) - rep_rmse(:, on_idx);  % positive = momentum helps
n_mom_wins = sum(diffs > 0);
p_sign = 2 * binocdf(min(n_mom_wins, N_REPEAT - n_mom_wins), N_REPEAT, 0.5);
[~, p_t] = ttest(diffs);
fprintf('\nPaired test: momentum_off − momentum_on (positive = momentum helps)\n');
fprintf('  Mean delta = %.3f mm  (momentum_on wins %d/%d reps)\n', mean(diffs), n_mom_wins, N_REPEAT);
fprintf('  t-test p = %.4f   sign test p = %.4f\n', p_t, p_sign);
sig = '';
if max(p_t, p_sign) < 0.05, sig = ' *'; end
if max(p_t, p_sign) < 0.01, sig = ' **'; end
fprintf('  Conservative (max of both p-values): %.4f%s\n', max(p_t, p_sign), sig);

%% Box plot
figure('Color','w','Position',[100 100 380 400]);
colors = [0.12 0.47 0.71; 0.85 0.33 0.10];
bp = boxplot(rep_rmse, 'Labels', {'With momentum','No momentum'}, 'Symbol','', 'Widths', 0.5);
set(bp, 'LineWidth', 1.5);
hold on;
h = findobj(gca, 'Tag', 'Box');
for vi = 1:numel(h)
    patch(get(h(vi),'XData'), get(h(vi),'YData'), colors(n_var+1-vi,:), ...
          'FaceAlpha', 0.3, 'EdgeColor', 'none');
end
rng(42);
for vi = 1:n_var
    vals = rep_rmse(:, vi);
    xj   = vi + 0.15*(rand(N_REPEAT,1)-0.5);
    scatter(xj, vals, 30, colors(vi,:), 'filled', 'MarkerFaceAlpha', 0.8);
end
all_vals = rep_rmse(:);
pad = 0.05 * (max(all_vals) - min(all_vals));
ylim([min(all_vals)-pad, max(all_vals)+pad]);
ylabel('RMSE (mm)');
title(sprintf('Direction momentum  (%d\\times%d-fold CV)', N_REPEAT, K));
grid on; box off;
saveas(gcf, fullfile(script_dir, 'momentum_comparison.png'));
fprintf('Box plot saved to momentum_comparison.png\n');


%% ── LOCAL HELPER ─────────────────────────────────────────────────────────
function overall_rmse = eval_decoder(estimator_fn, testData, modelParams)
[nBlocks, nDirs] = size(testData);
sq_err = 0;
n_pts  = 0;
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
            sq_err = sq_err + norm(actual - [dx; dy])^2;
            n_pts  = n_pts + 1;
        end
    end
end
overall_rmse = sqrt(sq_err / n_pts);
end
