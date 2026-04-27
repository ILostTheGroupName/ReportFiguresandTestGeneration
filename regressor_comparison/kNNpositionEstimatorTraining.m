%%% Team Members: Elif, Sam, Ewan, Rhianne, Naoise
%%% BMI Spring 2026

function modelParameters = kNNpositionEstimatorTraining(training_data, opts_override)
% kNNpositionEstimatorTraining  Training for pure kNN trajectory-following decoder.
%
% Pipeline:
%   1. Spike preprocessing: bin -> sqrt -> EMA -> firing rate
%   2. Remove low-rate neurons
%   3. Per-bin PCA -> LDA -> Mahalanobis classifier
%   4. Store per-trial initial firing rates and full trajectories for kNN lookup
%
% At test time the position is estimated purely by finding k nearest training
% trials (in initial-FR space) and returning a weighted average of their
% stored relative trajectories at the current timestep — no regression.

[nTrials, nDirs] = size(training_data);
nNeurons = size(training_data(1,1).spikes, 1);

%% CONFIGURATION
opts = struct( ...
    'bin_size',      20,    ...
    'alpha',         0.35,  ...
    'pca_thr',       0.44,  ...
    'lda_dim',       7,     ...
    'lda_reg',       0.3,   ...
    'start_ms',      320,   ...
    'pcr_thr',       0.65,  ...
    'n_vigor_cls',   3,     ...
    'pos_smooth',    0.9,   ...
    'car',           false, ...
    'knn_traj',      13,    ...
    'fallback_mult', 100,   ...
    'lasso_lambda',  0.1,   ...
    'lms_lr',        0.5,   ...
    'lms_epochs',    100    ...
);
if nargin >= 2 && ~isempty(opts_override)
    for f = fieldnames(opts_override)'
        opts.(f{1}) = opts_override.(f{1});
    end
end

bs       = opts.bin_size;
start_ms = opts.start_ms;

spike_lengths = cellfun(@(sp) size(sp,2), {training_data.spikes});
min_T    = min(spike_lengths);
stop_ms  = floor((min_T - start_ms) / bs) * bs + start_ms;
time_ms  = start_ms:bs:stop_ms;
num_bins = time_ms / bs;

modelParameters.opts     = opts;
modelParameters.start_ms = start_ms;
modelParameters.stop_ms  = stop_ms;
modelParameters.n_dirs   = nDirs;
modelParameters.nTrials  = nTrials;
modelParameters.nNeurons = nNeurons;
modelParameters.classT   = start_ms;

%% 1. PREPROCESSING
prep = preprocess_trials(training_data, opts);
n_neurons = size(prep(1,1).rate, 1);
modelParameters.n_neurons = n_neurons;

[feat_full, ~] = build_feature_matrix(prep, n_neurons, num_bins(end));
removed = find_low_rate_neurons(feat_full, n_neurons);
modelParameters.removed_neurons = removed;

%% 2. INITIAL FIRING RATES (for kNN neighbour search)
trialFR = zeros(nNeurons, nTrials, nDirs);
for k = 1:nDirs
    for n = 1:nTrials
        sp   = training_data(n,k).spikes;
        endT = min(start_ms, size(sp, 2));
        trialFR(:, n, k) = mean(sp(:, 1:endT), 2);
    end
end
modelParameters.trialFR = trialFR;

%% 3. PER-TIME-BIN PCA + LDA (classifier only — no regression)
for bi = 1:numel(time_ms)
    nb = num_bins(bi);

    [feat, labels] = build_feature_matrix(prep, n_neurons, nb);
    feat(removed, :) = [];

    [score, ~]       = pca_reduce(feat, opts.pca_thr);
    [lda_out, lda_w] = lda_train(feat, score, labels, opts.lda_dim, nTrials, opts.lda_reg);

    modelParameters.class(bi).nb          = nb;
    modelParameters.class(bi).lda_outputs = lda_out;
    modelParameters.class(bi).mean_firing = mean(feat, 2);
    modelParameters.class(bi).labels      = labels(:)';

    lda_d         = size(lda_w, 1);
    centroids     = zeros(lda_d, nDirs);
    lda_residuals = zeros(lda_d, nTrials * nDirs);
    for k = 1:nDirs
        cols_k = (k-1)*nTrials+1 : k*nTrials;
        centroids(:,k) = mean(lda_w(:, cols_k), 2);
        lda_residuals(:, cols_k) = lda_w(:, cols_k) - centroids(:,k);
    end
    Sw_lda = (lda_residuals * lda_residuals') / (nTrials * nDirs - nDirs);
    Sw_lda = (1 - opts.lda_reg) * Sw_lda + opts.lda_reg * (trace(Sw_lda)/lda_d) * eye(lda_d);

    modelParameters.class(bi).lda_centroids = centroids;
    modelParameters.class(bi).invSw_lda     = inv(Sw_lda);
end

%% 4. kNN TRAJECTORY DATA
dirTrajLen = zeros(nTrials, nDirs);
for k = 1:nDirs
    for n = 1:nTrials
        dirTrajLen(n, k) = size(training_data(n,k).spikes, 2);
    end
end
maxT = max(dirTrajLen(:));

sumRelTraj = zeros(2, maxT, nDirs);
cntTraj    = zeros(maxT, nDirs);
dirRelTraj = cell(nTrials, nDirs);
for k = 1:nDirs
    for n = 1:nTrials
        T_n  = dirTrajLen(n, k);
        pos  = training_data(n,k).handPos(1:2, 1:T_n);
        rel  = pos - pos(:, 1);
        dirRelTraj{n, k}        = rel;
        sumRelTraj(:, 1:T_n, k) = sumRelTraj(:, 1:T_n, k) + rel;
        cntTraj(1:T_n, k)       = cntTraj(1:T_n, k) + 1;
    end
end
cntTraj(cntTraj == 0) = 1;
meanRelTraj = sumRelTraj ./ reshape(cntTraj, 1, maxT, nDirs);

% Padded 4D array: [2 x maxT x nTrials x nDirs]
dirRelTrajPad = zeros(2, maxT, nTrials, nDirs);
for k = 1:nDirs
    for n = 1:nTrials
        T_n = dirTrajLen(n, k);
        dirRelTrajPad(:, 1:T_n, n, k) = dirRelTraj{n, k};
        if T_n < maxT
            dirRelTrajPad(:, T_n+1:maxT, n, k) = repmat(dirRelTraj{n,k}(:, T_n), 1, maxT - T_n);
        end
    end
end

modelParameters.dirRelTrajPad = dirRelTrajPad;
modelParameters.dirTrajLen    = dirTrajLen;
modelParameters.meanRelTraj   = meanRelTraj;
modelParameters.maxT          = maxT;
modelParameters.kNN           = opts.knn_traj;
end

%% LOCAL FUNCTIONS

function prep = preprocess_trials(data, opts)
[n_trials, n_dirs] = size(data);
bs     = opts.bin_size;
alpha  = opts.alpha;
do_car = opts.car;

spike_lengths = cellfun(@(sp) size(sp,2), {data.spikes});
max_T = max(spike_lengths);
prep(n_trials, n_dirs) = struct('rate', []);

for k = 1:n_dirs
    for n = 1:n_trials
        sp = data(n,k).spikes;
        sp(isnan(sp)) = 0;
        nNeur  = size(sp, 1);
        T_raw  = size(sp, 2);
        if T_raw < max_T
            sp(:, T_raw+1:max_T) = 0;
        end
        nb       = floor(max_T / bs);
        sp_trunc = sp(:, 1:nb*bs);
        binned   = squeeze(sum(reshape(sp_trunc, nNeur, bs, nb), 2));
        binned   = sqrt(binned);
        ema      = filter(alpha, [1, -(1-alpha)], binned, [], 2);
        rate     = ema / (bs / 1000);
        if do_car
            rate = rate - mean(rate, 1);
        end
        prep(n,k).rate = rate;
    end
end
end

function [feat, labels] = build_feature_matrix(prep, n_neurons, nb)
[n_trials, n_dirs] = size(prep);
n_cols = n_trials * n_dirs;
feat   = zeros(n_neurons * nb, n_cols);
labels = zeros(n_cols, 1);
for k = 1:n_dirs
    for n = 1:n_trials
        col = (k-1)*n_trials + n;
        rate_block   = prep(n,k).rate(:, 1:nb);
        feat(:, col) = rate_block(:);
        labels(col)  = k;
    end
end
end

function bad = find_low_rate_neurons(feat, n_neurons)
mu_per_neuron = mean(reshape(feat, n_neurons, []), 2);
bad = find(mu_per_neuron < 0.5)';
end

function [score, nPC] = pca_reduce(data, thr)
dc      = data - mean(data, 2);
G       = dc' * dc;
[V, D]  = eig(G);
[d, si] = sort(diag(D), 'descend');
V       = V(:, si);
frac    = d / (sum(d) + 1e-12);
nPC     = find(cumsum(frac) >= thr, 1);
if isempty(nPC), nPC = size(V, 2); end
d_reg   = max(d(1:nPC), 1e-12);
score   = dc * V(:, 1:nPC) * diag(1 ./ sqrt(d_reg));
end

function [outputs, weights] = lda_train(data, score, labels, lda_dim, n_per_cls, lda_reg)
if nargin < 6, lda_reg = 0; end
n_dirs = max(labels);
n_pc   = size(score, 2);
mu     = mean(data, 2);

Z    = score' * (data - mu);
Zk   = reshape(Z, n_pc, n_per_cls, n_dirs);
mk   = squeeze(mean(Zk, 2));
mu_z = mean(Z, 2);

Zc = Zk - reshape(mk, n_pc, 1, n_dirs);
Zc = reshape(Zc, n_pc, []);
SW = Zc * Zc';

if lda_reg > 0
    SW = (1 - lda_reg) * SW + lda_reg * (trace(SW)/n_pc) * eye(n_pc);
end

D  = mk - mu_z;
SB = n_per_cls * (D * D');

[V, E]  = eig(pinv(SW) * SB);
[~, si] = sort(diag(E), 'descend');
n_ld    = min(lda_dim, size(V, 2));
W       = V(:, si(1:n_ld));

outputs = score * W;
weights = W' * Z;
end
