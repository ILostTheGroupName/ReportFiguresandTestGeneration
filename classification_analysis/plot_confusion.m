%% plot_confusion.m
% Plots a normalised confusion matrix (rows = true direction, cols = predicted)
% using data from classification_results.mat.
%
% Metrics reported:
%   Overall accuracy, chance (1/nDirs), balanced accuracy (macro recall),
%   Cohen's kappa

script_dir = fileparts(mfilename('fullpath'));
load(fullfile(script_dir, 'classification_results.mat'));

font_size  = 11;
fig_width  = 12;
fig_height = 11;

%% Timebin selection
% 'premovement'  — aggregate timebins up to movement onset (<=320 ms)  [pre-movement only]
% 'postmovement' — aggregate timebins after movement onset (>320 ms)
% 'aggregate'    — aggregate all timebins
% 'first'        — single earliest timebin only
% 'final'        — single final timebin only
% numeric        — single specific time in ms, e.g. 400
movement_onset_ms = 320;
% Set mode to movement_onset_ms (numeric) to match the "pre-movement accuracy"
% reported by plot_mi_analysis — uses all 16 bins of preparatory data as features.
% Use 'premovement' to average over the whole preparatory period (includes
% early low-accuracy timebins and gives a lower number).
mode = movement_onset_ms;

pre_mask  = time_ms_ax <= movement_onset_ms;
post_mask = time_ms_ax >  movement_onset_ms;

switch mode
    case 'premovement'
        C_raw    = sum(conf_by_time(:,:, pre_mask), 3);
        mode_lbl = sprintf('pre-movement only  (%d–%d ms)', ...
                           time_ms_ax(1), movement_onset_ms);
    case 'postmovement'
        C_raw    = sum(conf_by_time(:,:, post_mask), 3);
        mode_lbl = sprintf('post-movement only  (%d–%d ms)', ...
                           time_ms_ax(find(post_mask,1)), time_ms_ax(end));
    case 'aggregate'
        C_raw    = sum(conf_by_time, 3);
        mode_lbl = sprintf('all timebins  (%d–%d ms)', time_ms_ax(1), time_ms_ax(end));
    case 'first'
        C_raw    = conf_by_time(:,:,1);
        mode_lbl = sprintf('first decode  (t = %.0f ms)', time_ms_ax(1));
    case 'final'
        C_raw    = conf_by_time(:,:,end);
        mode_lbl = sprintf('final timebin  (t = %.0f ms)', time_ms_ax(end));
    otherwise  % numeric ms value
        [~, bi] = min(abs(time_ms_ax - mode));
        C_raw    = conf_by_time(:,:,bi);
        mode_lbl = sprintf('t = %.0f ms', time_ms_ax(bi));
end

N      = sum(C_raw(:));

% Row-normalise: each row = recall for that true class (sums to 1)
row_sum = sum(C_raw, 2);
C_norm  = C_raw ./ max(row_sum, 1);

%% Metrics
acc      = sum(diag(C_raw)) / N;
chance   = 1 / nDirs;
bal_acc  = mean(diag(C_norm));        % mean per-class recall
Pe       = sum((sum(C_raw,2)/N) .* (sum(C_raw,1)/N)');
kappa    = (acc - Pe) / (1 - Pe);

fprintf('\n--- Confusion matrix metrics (%s) ---\n', mode_lbl);
fprintf('  Observations     : %d\n',    N);
fprintf('  Accuracy         : %.1f%%\n', acc*100);
fprintf('  Chance           : %.1f%%  (1/%d)\n', chance*100, nDirs);
fprintf('  Balanced accuracy: %.1f%%\n', bal_acc*100);
fprintf('  Cohen''s kappa    : %.3f\n',  kappa);

%% Figure
f = figure('Color','w');
f.Units = 'centimeters';
f.Position = [3, 3, fig_width, fig_height];
set(f,'DefaultAxesFontSize', font_size, 'DefaultTextFontSize', font_size, ...
      'DefaultAxesFontName','Times',    'DefaultTextFontName','Times');

ax = axes('Parent', f);
imagesc(ax, C_norm);
colormap(ax, flipud(gray));
clim([0 1]);
cb = colorbar(ax);
cb.Label.String = 'Recall (fraction of true class)';
cb.Label.FontSize = font_size;

%% Cell annotations
for r = 1:nDirs
    for c = 1:nDirs
        val = C_norm(r, c);
        txt = sprintf('%.0f%%', val*100);
        clr = [1 1 1] * (val > 0.5);   % white text on dark cells, black on light
        text(ax, c, r, txt, 'HorizontalAlignment','center', ...
             'VerticalAlignment','middle', 'FontSize', font_size-2, ...
             'FontName','Times', 'Color', clr, 'FontWeight','bold');
    end
end

lbl = arrayfun(@(k) sprintf('Dir %d', k), 1:nDirs, 'UniformOutput', false);
set(ax, 'XTick',1:nDirs, 'XTickLabel',lbl, 'XTickLabelRotation',45, ...
        'YTick',1:nDirs, 'YTickLabel',lbl);
xlabel(ax, 'Predicted direction', 'FontWeight','bold');
ylabel(ax, 'True direction',      'FontWeight','bold');
title(ax, 'Direction confusion matrix at movement onset (320 ms)', ...
      'FontSize', font_size+1);



exportgraphics(f, fullfile(script_dir,'confusion_matrix.pdf'), 'ContentType','vector');
fprintf('Saved confusion_matrix.pdf\n');
