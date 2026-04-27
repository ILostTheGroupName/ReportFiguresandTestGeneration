%% plot_mi_analysis.m
% Plots mutual information (bits) over trial time, using classification_results.mat.
% Vertical dotted line marks movement onset (start_ms = 320 ms).
% MI is bounded by H_true = log2(nDirs) = 3 bits for 8 uniform directions.

script_dir = fileparts(mfilename('fullpath'));
load(fullfile(script_dir, 'classification_results.mat'));

font_size    = 11;
fig_width    = 14;
fig_height   = 7;
movement_onset_ms = 320;   % vertical marker: end of preparatory period

%% Compute MI and accuracy at each timebin, per repetition
mi_mat  = zeros(n_timebins, N_REPEAT);   % MI (bits)
acc_mat = zeros(n_timebins, N_REPEAT);   % accuracy (0–1)
h_pred_mat = zeros(n_timebins, N_REPEAT); % entropy of predicted distribution

for r = 1:N_REPEAT
    for bi = 1:n_timebins
        C = conf_per_rep(:,:,bi,r);
        total = sum(C(:));
        if total < 2, continue; end

        acc_mat(bi,r) = sum(diag(C)) / total;

        P  = C / total;
        p_true = sum(P, 2);   % [nDirs x 1]  row marginals (true)
        p_pred = sum(P, 1);   % [1 x nDirs]  col marginals (pred)

        % Mutual information: MI = sum_{i,j} p(i,j) * log2(p(i,j)/(p_true(i)*p_pred(j)))
        outer  = p_true * p_pred;      % [nDirs x nDirs] outer product
        mask   = P > 0 & outer > 0;
        mi_mat(bi,r) = sum(P(mask) .* log2(P(mask) ./ outer(mask)));

        % Entropy of predictions: H(pred) = -sum p_pred * log2(p_pred)
        pp = p_pred(p_pred > 0);
        h_pred_mat(bi,r) = -sum(pp .* log2(pp));
    end
end

%% Summary statistics
mi_mean  = mean(mi_mat,  2);
mi_std   = std(mi_mat,   0, 2);
acc_mean = mean(acc_mat, 2);
acc_std  = std(acc_mat,  0, 2);
H_true   = log2(nDirs);

%% Console summary
[peak_mi, bi_peak] = max(mi_mean);
[~, bi_onset] = min(abs(time_ms_ax - movement_onset_ms));
fprintf('\n--- MI analysis summary ---\n');
fprintf('  Max possible MI      : %.3f bits  (log2(%d))\n', H_true, nDirs);
fprintf('  MI at movement onset : %.3f ± %.3f bits  (%.0f%% of max)\n', ...
        mi_mean(bi_onset), mi_std(bi_onset), 100*mi_mean(bi_onset)/H_true);
fprintf('  Acc at movement onset: %.1f ± %.1f%%\n', ...
        acc_mean(bi_onset)*100, acc_std(bi_onset)*100);
fprintf('  Peak MI              : %.3f bits  at t=%.0f ms\n', peak_mi, time_ms_ax(bi_peak));
fprintf('  MI at final bin      : %.3f ± %.3f bits\n', mi_mean(end), mi_std(end));
fprintf('  Acc at final bin     : %.1f ± %.1f%%\n', acc_mean(end)*100, acc_std(end)*100);

%% Figure
f = figure('Color','w');
f.Units = 'centimeters';
f.Position = [3, 3, fig_width, fig_height];
set(f,'DefaultAxesFontSize',font_size,'DefaultTextFontSize',font_size,...
      'DefaultAxesFontName','Times',  'DefaultTextFontName','Times');

t  = time_ms_ax;
ax = axes('Parent', f);
hold on;

% Shaded ± std band
fill([t, fliplr(t)], [(mi_mean+mi_std)', fliplr((mi_mean-mi_std)')], ...
     [0.12 0.47 0.71], 'FaceAlpha',0.25,'EdgeColor','none');

% Mean MI line
plot(t, mi_mean, 'Color',[0.12 0.47 0.71], 'LineWidth',2);

% Horizontal reference: theoretical maximum (label on left to avoid clash)
yline(H_true, '--k', sprintf('Max = %.2f bits', H_true), ...
      'LabelHorizontalAlignment','left','FontSize',font_size-1);

% Vertical dotted line: movement onset + MI value at that point
xline(movement_onset_ms, ':k', 'LineWidth',1.5);
text(movement_onset_ms+8, H_true*0.08, 'Movement onset', ...
     'FontSize',font_size-2,'FontName','Times','Color',[0.3 0.3 0.3]);

% MI value at movement onset — annotate on the curve
mi_at_onset = mi_mean(bi_onset);
plot(movement_onset_ms, mi_at_onset, 'ko', 'MarkerFaceColor','k', 'MarkerSize',6);
text(movement_onset_ms-12, mi_at_onset, sprintf('%.2f bits', mi_at_onset), ...
     'FontSize',font_size-1,'FontName','Times', ...
     'HorizontalAlignment','right','VerticalAlignment','middle');

% Annotate peak — place label below marker to avoid the Max line
plot(t(bi_peak), peak_mi, 'rv','MarkerFaceColor','r','MarkerSize',8);
text(t(bi_peak), peak_mi - H_true*0.08, sprintf('%.2f bits', peak_mi), ...
     'Color','r','FontSize',font_size-1, ...
     'HorizontalAlignment','center','VerticalAlignment','top');

xlabel('Trial time (ms)', 'FontWeight','bold');
ylabel('Mutual information (bits)', 'FontWeight','bold');
title('Direction classifier Mutual Information', ...
      'FontSize',font_size+1);
ylim([0, H_true * 1.12]);
xlim([t(1)-10, t(end)+10]);
grid on; box off; hold off;

exportgraphics(f, fullfile(script_dir,'mi_analysis.pdf'), 'ContentType','vector');
fprintf('Saved mi_analysis.pdf\n');
