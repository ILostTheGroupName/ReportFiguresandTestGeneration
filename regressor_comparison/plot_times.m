%% plot_times.m
% Plots per-variant wall-clock times from cv_results.mat.
% time_all is [n_folds x n_var] total time (train + estimate) per fold.

script_dir = fileparts(mfilename('fullpath'));
load(fullfile(script_dir, 'cv_results.mat'));  % rmse_all, time_all, variants, K, N_REPEAT
variants(strcmp(variants, 'Submitted')) = {'Blend'};  % backward-compat rename

% --- Configuration ---
show = {'Blend', 'PCR', 'Lasso', 'Mean', 'kNN', 'Ridge'};  % LMS excluded
fig_width  = 14;
fig_height = 10;
font_size  = 11;

% --- Data Preparation ---
% Aggregate to per-repetition mean time (same treatment as RMSE)
rep_time = squeeze(mean(reshape(time_all, K, N_REPEAT, numel(variants)), 1));  % [N_REPEAT x n_var]

keep      = cellfun(@(s) find(strcmp(variants, s)), show);
plot_time = rep_time(:, keep);
plot_lbls = variants(keep);
n_show    = numel(keep);

% Mean time per rep across all folds (seconds)
mean_t = mean(plot_time, 1, 'omitnan');
std_t  = std(plot_time,  0, 1, 'omitnan');

% --- Figure Setup ---
f = figure('Color', 'w');
f.Units = 'centimeters';
f.Position = [5, 5, fig_width, fig_height];
set(f, 'DefaultAxesFontSize', font_size);
set(f, 'DefaultTextFontSize', font_size);
set(f, 'DefaultAxesFontName', 'Times');
set(f, 'DefaultTextFontName', 'Times');

% --- Bar chart with error bars ---
colors = lines(n_show);
ax = gca;
hold on;
for vi = 1:n_show
    bar(vi, mean_t(vi), 0.6, 'FaceColor', colors(vi,:), 'FaceAlpha', 0.7, 'EdgeColor', 'none');
end
errorbar(1:n_show, mean_t, std_t, 'k.', 'LineWidth', 1.2, 'CapSize', 6);

% Jittered raw points
rng(42);
for vi = 1:n_show
    vals = plot_time(:, vi);
    ok   = ~isnan(vals);
    xj   = vi + 0.12*(rand(sum(ok),1)-0.5);
    scatter(xj, vals(ok), 24, colors(vi,:), 'filled', 'MarkerFaceAlpha', 0.7);
end

% --- Labels and Polish ---
set(ax, 'XTick', 1:n_show, 'XTickLabel', plot_lbls);
ylabel('Time per fold (s)', 'FontWeight', 'bold');
title(sprintf('Decoder Compute Time'), 'FontSize', font_size+1);
grid on;
set(ax, 'Layer', 'top', 'GridAlpha', 0.3);
box off;
xlim([0.4, n_show+0.6]);
pad = 0.1 * max(mean_t + std_t);
ylim([0, max(mean_t + std_t) + pad]);

% --- Print summary to console ---
fprintf('\n%-10s  %12s\n', 'Variant', 'Time mean ± std (s)');
fprintf('%s\n', repmat('-',1,26));
for vi = 1:n_show
    fprintf('%-10s  %.2f ± %.2f\n', plot_lbls{vi}, mean_t(vi), std_t(vi));
end

% --- PDF Export ---
exportgraphics(f, fullfile(script_dir, 'regressor_times.pdf'), 'ContentType', 'vector');
fprintf('\nPlot saved as regressor_times.pdf\n');
