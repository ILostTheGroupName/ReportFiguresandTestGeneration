%% plot_momentum_comparison.m
% Repeated k-fold CV comparing decoding with vs without the 3-step direction
% momentum buffer.
%
% Training is SHARED per fold — both estimators see the same model parameters,
% so any RMSE difference is attributable only to the momentum buffer.
%
% Run from the no_momentum/ folder:  >> plot_momentum_comparison

clc; close all;
script_dir = fileparts(mfilename('fullpath'));
load(fullfile(script_dir, '..', 'monkeydata0.mat'));

K        = 5;
N_REPEAT = 5;
n_total  = size(trial, 1);
variants = {'momentum_on', 'momentum_off'};
labels   = {'With momentum', 'No momentum'};
n_var    = numel(variants);
n_folds  = K * N_REPEAT;

rmse_all    = zeros(n_folds, n_var);
dir_rmse_all = zeros(n_folds, n_var, 8);   % per-direction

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

        % Train ONCE per fold — shared between both estimator variants
        cd(orig_dir);
        modelParams = positionEstimatorTraining(trainingData);

        for v = 1:n_var
            cd(fullfile(orig_dir, variants{v}));
            [rmse_all(fold_idx,v), dir_rmse_all(fold_idx,v,:)] = ...
                eval_decoder(@positionEstimator, testData, modelParams);
            cd(orig_dir);
            fprintf('    %-16s  RMSE = %.2f mm\n', variants{v}, rmse_all(fold_idx,v));
        end
    end
end

cd(orig_dir);
save(fullfile(script_dir, 'momentum_cv_results.mat'), ...
     'rmse_all', 'dir_rmse_all', 'variants', 'K', 'N_REPEAT');
fprintf('\nResults saved to momentum_cv_results.mat\n');

%% Aggregate — per-repetition means are the independent unit of analysis
rep_rmse     = squeeze(mean(reshape(rmse_all,     K, N_REPEAT, n_var),    1));  % [N_REPEAT x n_var]
rep_dir_rmse = squeeze(mean(reshape(dir_rmse_all, K, N_REPEAT, n_var, 8), 1));  % [N_REPEAT x n_var x 8]
mean_dir     = squeeze(mean(rep_dir_rmse, 1));  % [n_var x 8]

%% Summary + stats
fprintf('\n%-16s  %16s\n', 'Variant', 'RMSE mean ± std (mm)');
fprintf('%s\n', repmat('-',1,36));
for v = 1:n_var
    fprintf('%-16s  %.2f ± %.2f\n', labels{v}, mean(rep_rmse(:,v)), std(rep_rmse(:,v)));
end

on_idx  = 1;  off_idx = 2;
diffs   = rep_rmse(:,off_idx) - rep_rmse(:,on_idx);  % positive = momentum helps
n_mom_wins = sum(diffs > 0);
p_sign = 2 * binocdf(min(n_mom_wins, N_REPEAT-n_mom_wins), N_REPEAT, 0.5);
[~, p_t] = ttest(diffs);
fprintf('\nPaired test (no momentum − with momentum):\n');
fprintf('  Mean delta = %.3f mm  (momentum wins %d/%d reps)\n', mean(diffs), n_mom_wins, N_REPEAT);
fprintf('  t-test p=%.4f   sign p=%.4f   conservative p=%.4f\n', p_t, p_sign, max(p_t,p_sign));

%% Figure
C_on  = [0.12 0.47 0.71];
C_off = [0.85 0.33 0.10];
colors = [C_on; C_off];
dir_labels = {'45°','90°','135°','180°','225°','270°','315°','360°'};

fig = figure('Units','centimeters','Position',[2 2 20 8],'Color','w');

%% Left — box plot with individual rep points
ax1 = subplot(1,2,1);
bp = boxplot(rep_rmse, 'Labels', labels, 'Symbol','', 'Widths', 0.5);
set(bp, 'LineWidth', 1.5);
hold on;
h = findobj(ax1, 'Tag', 'Box');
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
all_vals = rep_rmse(:);
pad = 0.08*(max(all_vals)-min(all_vals));
ylim([min(all_vals)-pad, max(all_vals)+pad]);
ylabel('RMSE (mm)');
title('Overall RMSE');
grid on; box off;

% Significance bracket
yl = ylim;
yb = yl(2) - 0.02*(yl(2)-yl(1));
line([1 2],[yb yb],'Color','k','LineWidth',0.8,'Parent',ax1);
sig_str = sprintf('p=%.3f', max(p_t,p_sign));
text(1.5, yb+0.01*(yl(2)-yl(1)), sig_str, ...
     'HorizontalAlignment','center','FontSize',7,'Parent',ax1);

%% Right — per-direction bar chart
ax2 = subplot(1,2,2);
bh = bar(mean_dir', 0.75);
bh(1).FaceColor = C_on;  bh(1).EdgeColor = 'none';
bh(2).FaceColor = C_off; bh(2).EdgeColor = 'none';
set(ax2, 'XTickLabel', dir_labels, 'XTick', 1:8, 'Box','off', 'TickDir','out');
ylabel('RMSE (mm)');
title('Per-Direction RMSE');
legend(labels, 'Location','northeast','FontSize',7);
grid on;

for ax = [ax1 ax2]
    set(ax,'FontSize',8,'LineWidth',0.8,'FontName','Helvetica');
end
sgtitle(sprintf('Direction Momentum Buffer  (%d\\times%d-fold CV)', N_REPEAT, K), ...
        'FontSize',10,'FontWeight','bold');

saveas(fig, fullfile(script_dir, 'figG_momentum_comparison.png'));
exportgraphics(fig, fullfile(script_dir, 'figG_momentum_comparison.pdf'), 'ContentType','vector');
fprintf('Saved figG_momentum_comparison.png / .pdf\n');


%% ── LOCAL HELPER ──────────────────────────────────────────────────────────
function [overall_rmse, dir_rmse] = eval_decoder(estimator_fn, testData, modelParams)
[nBlocks, nDirs] = size(testData);
dir_mse = zeros(nDirs, 1);
dir_n   = zeros(nDirs, 1);
for tr = 1:nBlocks
    for direc = 1:nDirs
        times          = 320:20:size(testData(tr,direc).spikes, 2);
        decodedHandPos = zeros(2, numel(times));
        mp             = modelParams;   % reset per trial — never write back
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
            dir_n(direc)   = dir_n(direc)   + 1;
        end
        % modelParams intentionally NOT updated — no state bleed between trials
    end
end
dir_rmse     = sqrt(dir_mse ./ max(dir_n, 1));
overall_rmse = sqrt(sum(dir_mse) / sum(dir_n));
end
