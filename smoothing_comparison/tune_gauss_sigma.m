%% tune_gauss_sigma.m
% Quick 1D sweep of gauss_sigma using a single fixed train/test split.
% Purpose: identify the best sigma ballpark before running full CV.
% Run from anywhere — paths are resolved relative to this script.

clc;
script_dir = fileparts(mfilename('fullpath'));
load(fullfile(script_dir, '..', 'monkeydata0.mat'));

rng(10);
ix           = randperm(size(trial, 1));
trainingData = trial(ix(1:50), :);
testData     = trial(ix(51:end), :);

sigma_vals = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0];
rmse_sigma = zeros(size(sigma_vals));

orig_dir = pwd;
cd(fullfile(script_dir, 'gaussian'));

for i = 1:numel(sigma_vals)
    opts_override.gauss_sigma = sigma_vals(i);
    modelParams = positionEstimatorTraining(trainingData, opts_override);
    rmse_sigma(i) = eval_decoder(@positionEstimator, testData, modelParams);
    fprintf('sigma=%.2f  RMSE=%.3f mm\n', sigma_vals(i), rmse_sigma(i));
end

cd(orig_dir);

[best_rmse, best_i] = min(rmse_sigma);
fprintf('\nBest sigma=%.2f  (RMSE=%.3f mm)\n', sigma_vals(best_i), best_rmse);

%% Plot
figure('Color','w','Position',[100 100 500 300]);
plot(sigma_vals, rmse_sigma, 'o-', 'LineWidth', 1.5, 'MarkerFaceColor','auto');
xline(sigma_vals(best_i), '--r', sprintf('best=%.2f', sigma_vals(best_i)), ...
      'LabelVerticalAlignment','bottom');
xlabel('Gaussian \sigma (bins)');
ylabel('RMSE (mm)');
title('Gaussian sigma sweep (single split)');
grid on; box off;


%% ── LOCAL HELPER ─────────────────────────────────────────────────────────
function [overall_rmse, dir_rmse] = eval_decoder(estimator_fn, testData, modelParams)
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
            dir_mse(direc) = dir_mse(direc) + norm(actual - [dx; dy])^2;
            dir_n(direc)   = dir_n(direc) + 1;
        end
    end
end

dir_rmse     = sqrt(dir_mse ./ max(dir_n, 1));
overall_rmse = sqrt(sum(dir_mse) / sum(dir_n));
end
