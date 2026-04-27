%% run_classification_analysis.m
% Evaluates the direction classifier (LDA) inside the submitted decoder.
%
% For each CV fold:
%   1. Train with positionEstimatorTraining
%   2. For each test trial, replicate the incremental EMA preprocessing
%      and Mahalanobis LDA classification at every timebin
%   3. Accumulate confusion matrices across timebins
%
% Outputs (classification_results.mat):
%   conf_by_time    [nDirs x nDirs x n_timebins]           – total counts, rows=true, cols=pred
%   conf_per_rep    [nDirs x nDirs x n_timebins x N_REPEAT]– per-repetition counts
%   time_ms_ax      [1 x n_timebins]                       – trial time axis (ms)
%   nDirs, K, N_REPEAT, n_timebins

clc;
script_dir    = fileparts(mfilename('fullpath'));
submitted_dir = fullfile(script_dir, '..', 'submitted_code');
orig_dir      = pwd;

load(fullfile(script_dir, '..', 'monkeydata0.mat'));
n_total = size(trial, 1);
nDirs   = size(trial, 2);
fprintf('Loaded data: %d trials x %d directions\n', n_total, nDirs);

K        = 5;
N_REPEAT = 5;   % reduce to 3 for a quick test run

% Initialised after first fold (timebins depend on training data length)
n_timebins   = [];
conf_by_time = [];
conf_per_rep = [];
time_ms_ax   = [];

for r = 1:N_REPEAT
    fprintf('\n=== Repeat %d / %d ===\n', r, N_REPEAT);
    rng(r);
    ix      = randperm(n_total);
    fold_id = zeros(n_total, 1);
    for f = 1:K
        fold_id(f:K:n_total) = f;
    end

    conf_rep = [];   % [nDirs x nDirs x n_timebins] for this repetition

    for fi = 1:K
        test_idx  = ix(fold_id == fi);
        train_idx = ix(fold_id ~= fi);
        trainingData = trial(train_idx, :);
        testData     = trial(test_idx,  :);
        nTest        = numel(test_idx);
        fprintf('  Fold %d/%d  (train=%d, test=%d)\n', fi, K, numel(train_idx), nTest);

        %% Train — use start_ms=20 so LDA models cover the full trial (1 bin onward)
        % The submitted decoder uses start_ms=320 (movement onset), giving only
        % 13 timebins all with ≥16 bins of preparatory data — accuracy is already
        % near-100% at bi=1.  Setting start_ms=20 trains LDA from the very first
        % bin so the accuracy/MI curve shows the rise from chance.
        cd(submitted_dir);
        mp = positionEstimatorTraining(trainingData, struct('start_ms', 20));
        cd(orig_dir);

        opts      = mp.opts;
        bs        = opts.bin_size;
        start_ms  = mp.start_ms;
        removed   = mp.removed_neurons;
        n_neurons = mp.n_neurons;
        nTB       = numel(mp.class);

        %% Initialise storage on first fold of first rep
        if isempty(n_timebins)
            n_timebins   = nTB;
            conf_by_time = zeros(nDirs, nDirs, n_timebins);
            conf_per_rep = zeros(nDirs, nDirs, n_timebins, N_REPEAT);
            time_ms_ax   = start_ms + (0:n_timebins-1) * bs;
        end
        if isempty(conf_rep)
            conf_rep = zeros(nDirs, nDirs, n_timebins);
        end
        nTB_use = min(nTB, n_timebins);

        %% Classify each test trial at every timebin
        for tr = 1:nTest
            for direc = 1:nDirs
                spikes  = testData(tr, direc).spikes;
                T_trial = size(spikes, 2);
                nb_all  = floor(T_trial / bs);
                if nb_all < 1, continue; end

                %% Full-trial EMA preprocessing (mirrors positionEstimator.m §1)
                sp     = spikes(:, 1:nb_all*bs);
                binned = sqrt(squeeze(sum(reshape(sp, n_neurons, bs, nb_all), 2)));
                if nb_all == 1, binned = binned(:); end
                rate = filter(opts.alpha, [1, -(1-opts.alpha)], binned, [], 2);
                rate = rate / (bs/1000);
                if opts.car
                    rate = rate - mean(rate, 1);
                end

                %% Classify at each timebin (mirrors positionEstimator.m §2–3)
                for bi = 1:nTB_use
                    nb_feat = mp.class(bi).nb;
                    if nb_feat > nb_all, continue; end

                    feat   = reshape(rate(:, 1:nb_feat), [], 1);
                    feat(removed) = [];

                    cls    = mp.class(bi);
                    proj   = cls.lda_outputs' * (feat - cls.mean_firing);
                    diffs  = proj - cls.lda_centroids;
                    dists  = sum(diffs .* (cls.invSw_lda * diffs), 1);
                    [~, pred] = min(dists);

                    conf_rep(direc, pred, bi) = conf_rep(direc, pred, bi) + 1;
                end
            end
        end
    end  % folds

    conf_by_time           = conf_by_time + conf_rep;
    conf_per_rep(:,:,:,r)  = conf_rep;
end  % reps

cd(orig_dir);

%% Save
save(fullfile(script_dir, 'classification_results.mat'), ...
     'conf_by_time', 'conf_per_rep', 'time_ms_ax', ...
     'nDirs', 'K', 'N_REPEAT', 'n_timebins');
fprintf('\nResults saved to classification_results.mat\n');

%% Quick console summary (final timebin)
C_final = conf_by_time(:,:,end);
N       = sum(C_final(:));
acc     = sum(diag(C_final)) / N;
chance  = 1 / nDirs;
Pe      = sum((sum(C_final,2)/N) .* (sum(C_final,1)/N)');
kappa   = (acc - Pe) / (1 - Pe);
bal_acc = mean(diag(C_final) ./ max(sum(C_final, 2), 1));
fprintf('\n--- Classification summary (final timebin: %.0f ms) ---\n', time_ms_ax(end));
fprintf('  Accuracy         : %.1f%%\n',  acc*100);
fprintf('  Chance           : %.1f%%\n',  chance*100);
fprintf('  Balanced accuracy: %.1f%%\n',  bal_acc*100);
fprintf('  Cohen kappa      : %.3f\n',    kappa);
