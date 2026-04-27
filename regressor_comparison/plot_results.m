%% plot_results_final.m
% Finalized plotting script for LaTeX report inclusion.
% Ensure cv_results.mat is in the same directory.

script_dir = fileparts(mfilename('fullpath'));
load(fullfile(script_dir, 'cv_results.mat'));  % rmse_all, variants, K, N_REPEAT
variants(strcmp(variants, 'Submitted')) = {'Blend'};  % backward-compat rename

% --- Configuration ---
show = {'Blend', 'PCR', 'Lasso', 'Mean', 'kNN', 'Ridge'};  % LMS excluded
fig_width = 14;   % width in cm (standard for 1-column papers)
fig_height = 10;  % height in cm
font_size = 11;   % match LaTeX 11pt

% --- Data Preparation ---
rep_rmse = squeeze(mean(reshape(rmse_all, K, N_REPEAT, numel(variants)), 1));
[tf, keep] = ismember(show, variants);
show      = show(tf);
keep      = keep(tf);
plot_rmse = rep_rmse(:, keep);
plot_lbls = variants(keep);
n_show = numel(keep);

% --- Figure Setup ---
f = figure('Color', 'w');
f.Units = 'centimeters';
f.Position = [5, 5, fig_width, fig_height];

% Set global font properties for this figure
set(f, 'DefaultAxesFontSize', font_size);
set(f, 'DefaultTextFontSize', font_size);
set(f, 'DefaultAxesFontName', 'Times');
set(f, 'DefaultTextFontName', 'Times');

% --- Main Plotting ---
colors = lines(n_show);
bp = boxplot(plot_rmse, 'Labels', plot_lbls, 'Symbol', '', 'Widths', 0.6);
set(bp, 'LineWidth', 1.2);

% Style the boxes
h = findobj(gca, 'Tag', 'Box');
for vi = 1:numel(h)
    patch(get(h(vi),'XData'), get(h(vi),'YData'), ...
          colors(n_show+1-vi,:), 'FaceAlpha', 0.25, 'EdgeColor', colors(n_show+1-vi,:));
end

% Add jittered raw data points
hold on;
rng(42); % Constant seed for reproducible jitter
for vi = 1:n_show
    vals = plot_rmse(:, vi);
    ok = ~isnan(vals);
    % Jitter points slightly around the center of each box
    xj = vi + 0.12 * (rand(sum(ok), 1) - 0.5);
    scatter(xj, vals(ok), 24, colors(vi,:), 'filled', 'MarkerFaceAlpha', 0.6);
end

% --- Labels and Polish ---
ylabel('RMSE (mm)', 'FontWeight', 'bold');
title(sprintf('Decoder Performance', N_REPEAT, K), 'FontSize', font_size + 1);

grid on; 
set(gca, 'Layer', 'top', 'GridAlpha', 0.3); % Keep grid behind data
box off;

% Adjust y-axis margin
all_vals = plot_rmse(~isnan(plot_rmse));
pad = 0.1 * (max(all_vals) - min(all_vals));
ylim([min(all_vals) - pad, max(all_vals) + pad]);

% --- PDF Export ---
% This command crops white space and saves as high-quality vector
exportgraphics(f, 'regressor_comparison.pdf', 'ContentType', 'vector');

fprintf('Plot saved as regressor_comparison.pdf\n');