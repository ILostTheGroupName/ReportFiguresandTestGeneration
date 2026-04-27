%% run_vigor_comparison.m
% Tests whether vigor-stratified trajectory anchors improve decoding.
%
% Variants:
%   vigor_on  — n_vigor_cls=3  (fast/medium/slow anchors, submitted default)
%   vigor_off — n_vigor_cls=1  (single mean anchor, no stratification)
%
% Training is shared per fold — same model except for vigor stratification.
% Methodology matches run_cv.m / run_smoothing_comparison.m exactly:
%   K=5, N_REPEAT=10, rng(r), interleaved folds, direct handPos indexing.
%
% Run from vigor_comparison/ folder:  >> run_vigor_comparison

clc;
script_dir   = fileparts(mfilename('fullpath'));
submitted_dir = fullfile(script_dir, '..', 'submitted_code');

load(fullfile(script_dir, '..', 'monkeydata0.mat'));
n_total = size(trial, 1);
fprintf('Loaded data: %d trials x %d directions\n', n_total, size(trial,2));

K        = 5;
N_REPEAT = 10;
n_folds  = K * N_REPEAT;
variants = {'vigor_on', 'vigor_off'};
n_var    = numel(variants);
rmse_all = NaN(n_folds, n_var);

opts_on  = struct('n_vigor_cls', 3);   % submitted default (fast/medium/slow)
opts_off = struct('n_vigor_cls', 1);   % single anchor — vigor disabled
opts_list = {opts_on, opts_off};

orig_dir = pwd;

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

        cd(submitted_dir);
        for v = 1:n_var
            modelParams = positionEstimatorTraining(trainingData, opts_list{v});
            rmse_all(fold_idx, v) = eval_decoder(@positionEstimator, testData, modelParams);
            fprintf('    %-12s  RMSE = %.2f mm\n', variants{v}, rmse_all(fold_idx, v));
        end
        cd(orig_dir);
    end
end

cd(orig_dir);
save(fullfile(script_dir, 'vigor_cv_results.mat'), 'rmse_all', 'variants', 'K', 'N_REPEAT');
fprintf('\nResults saved to vigor_cv_results.mat\n');

%% Summary
rep_rmse = squeeze(mean(reshape(rmse_all, K, N_REPEAT, n_var), 1));  % [N_REPEAT x n_var]

fprintf('\n%-14s  %16s\n', 'Variant', 'RMSE mean ± std (mm)');
fprintf('%s\n', repmat('-',1,34));
for v = 1:n_var
    fprintf('%-14s  %.2f ± %.2f\n', variants{v}, mean(rep_rmse(:,v)), std(rep_rmse(:,v)));
end
fprintf('(± std across n=%d independent repetitions)\n', N_REPEAT);

%% Paired test: vigor_off − vigor_on  (positive = vigor helps)
on_idx  = 1;  off_idx = 2;
diffs   = rep_rmse(:, off_idx) - rep_rmse(:, on_idx);
n_wins  = sum(diffs > 0);
p_sign  = 2 * binocdf(min(n_wins, N_REPEAT-n_wins), N_REPEAT, 0.5);
[~,p_t] = ttest(diffs);
fprintf('\nPaired test: vigor_off − vigor_on  (positive = vigor helps)\n');
fprintf('  Mean delta = %.3f mm  (vigor wins %d/%d reps)\n', mean(diffs), n_wins, N_REPEAT);
fprintf('  t-test p=%.4f   sign p=%.4f   conservative p=%.4f\n', p_t, p_sign, max(p_t,p_sign));

%% Box plot
figure('Color','w','Position',[100 100 360 420]);
colors = [0.12 0.47 0.71; 0.85 0.33 0.10];
bp = boxplot(rep_rmse, 'Labels', {'Vigor on','Vigor off'}, 'Symbol','', 'Widths', 0.5);
set(bp, 'LineWidth', 1.5);
hold on;
h = findobj(gca,'Tag','Box');
for vi = 1:numel(h)
    patch(get(h(vi),'XData'), get(h(vi),'YData'), colors(n_var+1-vi,:), ...
          'FaceAlpha', 0.3, 'EdgeColor','none');
end
rng(42);
for vi = 1:n_var
    vals = rep_rmse(:,vi);
    xj   = vi + 0.12*(rand(N_REPEAT,1)-0.5);
    scatter(xj, vals, 30, colors(vi,:), 'filled', 'MarkerFaceAlpha', 0.8);
end
all_v = rep_rmse(:);
pad = 0.08*(max(all_v)-min(all_v));
ylim([min(all_v)-pad, max(all_v)+pad]);
ylabel('RMSE (mm)');
title(sprintf('Vigor stratification  (%d\\times%d-fold CV)', N_REPEAT, K));
grid on; box off;
saveas(gcf, fullfile(script_dir, 'vigor_comparison.png'));
fprintf('Plot saved to vigor_comparison.png\n');


%% ── LOCAL HELPER ──────────────────────────────────────────────────────────
function overall_rmse = eval_decoder(estimator_fn, testData, modelParams)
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
            dir_mse(direc) = dir_mse(direc) + norm(actual - [dx;dy])^2;
            dir_n(direc)   = dir_n(direc) + 1;
        end
    end
end
overall_rmse = sqrt(sum(dir_mse) / sum(dir_n));
end
