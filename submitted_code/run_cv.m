%% run_cv.m
% Evaluates the submitted decoder using the same 5x10-fold repeated CV
% methodology as run_smoothing_comparison.m (identical fold assignment,
% seeds, eval harness) so results are directly comparable.
%
% Run from the submitted_code/ folder:  >> run_cv

clc;
script_dir = fileparts(mfilename('fullpath'));
cd(script_dir);

load(fullfile(script_dir, '..', 'monkeydata0.mat'));
n_total  = size(trial, 1);
fprintf('Loaded data: %d trials x %d directions\n', n_total, size(trial,2));

K        = 5;
N_REPEAT = 10;
n_folds  = K * N_REPEAT;
rmse_all = NaN(n_folds, 1);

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

        fprintf('  Fold %d/%d  (train=%d, test=%d) ... ', f, K, ...
                numel(train_blocks), numel(test_blocks));

        modelParams = positionEstimatorTraining(trainingData);
        rmse_all(fold_idx) = eval_decoder(@positionEstimator, testData, modelParams);

        fprintf('RMSE = %.2f mm\n', rmse_all(fold_idx));
    end
end

save(fullfile(script_dir, 'cv_results.mat'), 'rmse_all', 'K', 'N_REPEAT');

%% Summary — per-repetition means are the independent unit of analysis
rep_rmse = mean(reshape(rmse_all, K, N_REPEAT), 1)';  % [N_REPEAT x 1]
fprintf('\nSubmitted decoder — %dx%d-fold CV\n', N_REPEAT, K);
fprintf('  Mean RMSE : %.2f mm\n',   mean(rep_rmse));
fprintf('  Std       : %.2f mm  (across %d independent repetitions)\n', std(rep_rmse), N_REPEAT);
fprintf('  Per-rep   : %s\n', sprintf('%.2f  ', rep_rmse));


%% ── LOCAL HELPER ──────────────────────────────────────────────────────────
function overall_rmse = eval_decoder(estimator_fn, testData, modelParams)
[nBlocks, nDirs] = size(testData);
dir_mse = zeros(nDirs, 1);
dir_n   = zeros(nDirs, 1);

for tr = 1:nBlocks
    for direc = 1:nDirs
        times          = 320:20:size(testData(tr,direc).spikes, 2);
        decodedHandPos = zeros(2, numel(times));
        mp             = modelParams;   % reset per trial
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
    end
end

overall_rmse = sqrt(sum(dir_mse) / sum(dir_n));
end
