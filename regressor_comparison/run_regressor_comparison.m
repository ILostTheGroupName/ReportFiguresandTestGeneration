%% run_regressor_comparison.m
% Repeated k-fold CV comparing position-regression variants:
%   PCR    — PCA + Tikhonov ridge
%   kNN    — pure kNN trajectory following
%   Mean   — mean position per (direction, timebin)
%   Lasso  — PCA + L1-regularised regression
%   LMS    — PCA + Widrow-Hoff gradient descent
%   Ridge  — global PCA + ridge regression
%   Blend  — PCR + kNN blended (submitted decoder)
%   Kalman — linear Kalman filter (state = position + velocity)
%
% ── SELECTIVE RUN ─────────────────────────────────────────────────────────
% Set run_only to a cell of variant names to compute only those variants,
% loading previously saved results for the rest.  Uses rng(rep) seeds so
% splits are reproducible across runs.
%
%   run_only = {};            % empty = run everything fresh
%   run_only = {'Kalman'};    % add only Kalman, load the rest from file
%   run_only = {'PCR','Ridge'};  % re-run specific variants
%
% NOTE: partial runs require that K and N_REPEAT match the saved file.
% ──────────────────────────────────────────────────────────────────────────

run_only = {};   % <-- edit this

%% Setup
script_dir = fileparts(mfilename('fullpath'));
cd(script_dir);

data_path = fullfile(script_dir, '..', 'monkeydata0.mat');
if ~isfile(data_path)
    error('Training data not found at:\n  %s', data_path);
end
S = load(data_path);
if isfield(S, 'trial'),          training_data = S.trial;
elseif isfield(S, 'monkeydata'), training_data = S.monkeydata;
else, f = fieldnames(S);         training_data = S.(f{1});
end
[nTrials, nDirs] = size(training_data);
fprintf('Loaded data: %d trials x %d directions\n', nTrials, nDirs);

%% CV parameters  (match run_cv.m for parity with submitted_code benchmark)
K        = 5;
N_REPEAT = 10;

%% Variant definitions
% Edit ONLY the variants line — train_fns/est_fns are looked up automatically.
% Available names:
%   'PCR'       — per-direction PCA + Tikhonov ridge (pure regression)
%   'kNN'       — pure kNN trajectory following
%   'Mean'      — mean position per (direction, timebin)
%   'Lasso'     — per-direction PCA + L1-regularised regression
%   'Ridge'     — global PCA + ridge regression
%   'Kalman'    — linear Kalman filter (state = position + velocity)
%   'Submitted' — full submitted decoder (PCR + kNN blend, as handed in)
variants = {'PCR', 'kNN', 'Mean', 'Lasso', 'Ridge', 'Kalman', 'Blend'};

% Master lookup — train_fns/est_fns are selected by name, never by position
all_names  = {'PCR',                          'kNN',                         'Mean',                         'Lasso',                         'Ridge',                         'Kalman',                         'Blend'};
all_train  = {@PCRpositionEstimatorTraining,  @kNNpositionEstimatorTraining, @MeanpositionEstimatorTraining, @LassopositionEstimatorTraining, @RidgepositionEstimatorTraining, @KalmanpositionEstimatorTraining, @BlendpositionEstimatorTraining};
all_est    = {@PCRpositionEstimator,          @kNNpositionEstimator,         @MeanpositionEstimator,         @LassopositionEstimator,         @RidgepositionEstimator,         @KalmanpositionEstimator,         @BlendpositionEstimator};

[~, vi_idx] = ismember(variants, all_names);
assert(all(vi_idx > 0), 'Unknown variant name — check spelling against all_names.');
train_fns = all_train(vi_idx);
est_fns   = all_est(vi_idx);

n_var   = numel(variants);
n_folds = K * N_REPEAT;

%% Initialise results — load existing for variants not being re-run
cv_path  = fullfile(script_dir, 'cv_results.mat');
rmse_all = NaN(n_folds, n_var);
time_all = NaN(n_folds, n_var);
run_flag = true(1, n_var);   % true = compute this variant

if ~isempty(run_only)
    if isfile(cv_path)
        saved = load(cv_path);
        if saved.K == K && saved.N_REPEAT == N_REPEAT
            for vi = 1:n_var
                if ~ismember(variants{vi}, run_only)
                    si = find(strcmp(saved.variants, variants{vi}));
                    if ~isempty(si)
                        rmse_all(:, vi) = saved.rmse_all(:, si);
                        time_all(:, vi) = saved.time_all(:, si);
                        run_flag(vi)    = false;
                        fprintf('Loaded saved results for %s\n', variants{vi});
                    end
                end
            end
        else
            warning('Saved K=%d/N_REPEAT=%d does not match K=%d/N_REPEAT=%d — running all.', ...
                    saved.K, saved.N_REPEAT, K, N_REPEAT);
            run_flag(:) = true;
        end
    else
        warning('run_only set but no cv_results.mat found — running all variants.');
    end
end

if all(~run_flag)
    fprintf('Nothing to compute — all variants loaded from file.\n');
end

%% Cross-validation
fold_idx = 0;
for rep = 1:N_REPEAT
    fprintf('\n=== Repeat %d / %d ===\n', rep, N_REPEAT);
    rng(rep);   % same seed + interleaved assignment = identical splits to run_cv.m
    ix = randperm(nTrials);

    fold_id = zeros(nTrials, 1);
    for f = 1:K
        fold_id(f:K:nTrials) = f;   % interleaved — matches run_cv.m / smoothing_comparison
    end

    for fi = 1:K
        fold_idx  = (rep-1)*K + fi;
        test_idx  = ix(fold_id == fi);
        train_idx = ix(fold_id ~= fi);

        train_data     = training_data(train_idx, :);
        test_data_fold = training_data(test_idx,  :);
        nTest          = numel(test_idx);

        fprintf('  Fold %d/%d  (train=%d, test=%d)\n', fi, K, numel(train_idx), nTest);

        for vi = 1:n_var
            if ~run_flag(vi), continue; end  % skip — already loaded

            t_train = tic;
            try
                mp = train_fns{vi}(train_data, []);
            catch ME
                warning('Training failed for %s fold %d rep %d: %s', ...
                        variants{vi}, fi, rep, ME.message);
                rmse_all(fold_idx, vi) = NaN;
                time_all(fold_idx, vi) = NaN;
                continue;
            end
            train_time = toc(t_train);

            % Evaluate on test trials
            max_T    = max(cellfun(@(s) size(s,2), {test_data_fold.spikes}));
            max_steps = nDirs * nTest * ceil(max_T / mp.opts.bin_size);
            sq_errs   = zeros(1, max_steps);
            n_sq      = 0;
            t_est_total = 0;

            for k = 1:nDirs
                for n = 1:nTest
                    td       = test_data_fold(n, k);
                    T_trial  = size(td.spikes, 2);
                    bs_      = mp.opts.bin_size;
                    start_   = mp.start_ms;

                    td.decodedHandPos = [];
                    td.startHandPos   = td.handPos(:, 1);
                    cur_mp = mp;

                    for t = start_ : bs_ : T_trial
                        td_t        = td;
                        td_t.spikes = td.spikes(:, 1:t);
                        t0 = tic;
                        try
                            [xh, yh, cur_mp] = est_fns{vi}(td_t, cur_mp);
                        catch ME2
                            warning('Estimator failed for %s: %s', variants{vi}, ME2.message);
                            xh = td.handPos(1,1);
                            yh = td.handPos(2,1);
                        end
                        t_est_total = t_est_total + toc(t0);

                        % Direct index — matches run_cv.m / smoothing_comparison harness
                        n_sq  = n_sq + 1;
                        sq_errs(n_sq) = (xh - td.handPos(1, t))^2 + ...
                                        (yh - td.handPos(2, t))^2;

                        if isempty(td.decodedHandPos)
                            td.decodedHandPos = [xh; yh];
                        else
                            td.decodedHandPos(:, end+1) = [xh; yh];
                        end
                    end
                end
            end

            rmse_all(fold_idx, vi) = sqrt(mean(sq_errs(1:n_sq)));
            time_all(fold_idx, vi) = train_time + t_est_total;
            fprintf('    %-8s  RMSE=%.2f mm  time=%.1f s\n', ...
                    variants{vi}, rmse_all(fold_idx, vi), time_all(fold_idx, vi));
        end
    end
end

%% Save (merged) results
save(cv_path, 'rmse_all', 'time_all', 'variants', 'K', 'N_REPEAT');
fprintf('\nResults saved to cv_results.mat\n');

%% Aggregate to per-repetition means
rep_rmse = squeeze(mean(reshape(rmse_all, K, N_REPEAT, n_var), 1));  % [N_REPEAT x n_var]

fprintf('\n%-8s  %16s\n', 'Variant', 'RMSE mean ± std (mm)');
fprintf('%s\n', repmat('-', 1, 30));
for vi = 1:n_var
    fprintf('%-8s  %.2f ± %.2f\n', variants{vi}, mean(rep_rmse(:,vi),'omitnan'), std(rep_rmse(:,vi),'omitnan'));
end
fprintf('(± std across n=%d independent repetitions)\n', N_REPEAT);

%% Paired t-tests vs PCR
pcr_idx = find(strcmp(variants, 'PCR'));
fprintf('\nPaired t-tests vs PCR (n=%d independent repetitions):\n', N_REPEAT);
fprintf('%-8s  %10s  %8s  %8s  %6s\n', 'Variant', 'p (t-test)', 'p (sign)', 'PCR wins', 'sig?');
fprintf('%s\n', repmat('-', 1, 48));
for vi = 1:n_var
    if vi == pcr_idx, continue; end
    diffs      = rep_rmse(:, vi) - rep_rmse(:, pcr_idx);  % positive = PCR wins
    n_pcr_wins = sum(diffs > 0, 'omitnan');
    p_sign     = 2 * binocdf(min(n_pcr_wins, N_REPEAT - n_pcr_wins), N_REPEAT, 0.5);
    [~, p_t]   = ttest(diffs);
    sig = '';
    if max(p_t, p_sign) < 0.001,    sig = '***';
    elseif max(p_t, p_sign) < 0.01, sig = '**';
    elseif max(p_t, p_sign) < 0.05, sig = '*';
    end
    fprintf('%-8s  %10.4f  %8.4f  %4d/%d   %6s\n', ...
            variants{vi}, p_t, p_sign, n_pcr_wins, N_REPEAT, sig);
end
fprintf('\nNote: sig threshold = conservative max(p_t, p_sign).\n');

%% Box plot
figure('Name','Regressor Comparison','Position',[100 100 820 500]);
hold on;
colours = lines(n_var);
bp = boxplot(rep_rmse, 'Labels', variants, 'Symbol', '');
set(bp, 'LineWidth', 1.5);
h = findobj(gca, 'Tag', 'Box');
for vi = 1:numel(h)
    patch(get(h(vi),'XData'), get(h(vi),'YData'), colours(n_var+1-vi,:), 'FaceAlpha', 0.35);
end
rng(42);
for vi = 1:n_var
    vals = rep_rmse(:, vi);
    ok   = ~isnan(vals);
    xj   = vi + 0.18*(rand(sum(ok),1)-0.5);
    scatter(xj, vals(ok), 30, colours(vi,:), 'filled', 'MarkerFaceAlpha', 0.7);
end
all_v = rep_rmse(~isnan(rep_rmse));
if ~isempty(all_v)
    pad = 0.05*(max(all_v)-min(all_v));
    ylim([min(all_v)-pad, max(all_v)+pad]);
end
ylabel('RMSE (mm)');
title(sprintf('Position regressor comparison  (%d\\times%d-fold CV)', N_REPEAT, K));
grid on; box off; hold off;
saveas(gcf, fullfile(script_dir, 'regressor_comparison.png'));
fprintf('Box plot saved to regressor_comparison.png\n');
