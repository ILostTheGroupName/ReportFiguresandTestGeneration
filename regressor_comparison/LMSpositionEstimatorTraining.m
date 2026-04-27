%%% Team Members: Elif, Sam, Ewan, Rhianne, Naoise
%%% BMI Spring 2026

function modelParameters = LMSpositionEstimatorTraining(training_data, opts_override)
% LMSpositionEstimatorTraining  Training for LMS (Widrow-Hoff) regression decoder.
%
% Pipeline:
%   1. Spike preprocessing: bin -> sqrt -> EMA -> firing rate
%   2. Remove low-rate neurons
%   3. Per-bin PCA -> LDA -> Mahalanobis classifier
%   4. Per-direction PCA + LMS (gradient descent) regression for position
%
% Same per-direction PCA as PCR but weights are fit using Widrow-Hoff
% gradient descent (100 epochs) instead of ridge regression.
% Step size: lr = opts.lms_lr / (norm(pca_pr,'fro')^2 / nTrials + 1e-12)
%
% The estimator code is identical to PCR since both store
% pca_sc, bx, by, avg_x, avg_y.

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
    'lms_epochs',    500    ...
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

%% 2. INITIAL FIRING RATES (stored for compatibility)
trialFR = zeros(nNeurons, nTrials, nDirs);
for k = 1:nDirs
    for n = 1:nTrials
        sp   = training_data(n,k).spikes;
        endT = min(start_ms, size(sp, 2));
        trialFR(:, n, k) = mean(sp(:, 1:endT), 2);
    end
end
modelParameters.trialFR = trialFR;

%% 3. VIGOR PRE-COMPUTATION
n_spd_bins = 5;
start_bin  = round(start_ms / bs);
trial_vigor = zeros(nDirs, nTrials);
for k = 1:nDirs
    for n = 1:nTrials
        bins = start_bin+1 : min(start_bin + n_spd_bins, size(prep(n,k).rate, 2));
        trial_vigor(k,n) = mean(prep(n,k).rate(:, bins), 'all');
    end
end

n_vc = opts.n_vigor_cls;
if n_vc > 1
    vigor_bounds = zeros(nDirs, n_vc - 1);
    for k = 1:nDirs
        vigor_bounds(k,:) = quantile(trial_vigor(k,:), (1:n_vc-1)/n_vc);
    end
    modelParameters.vigor_bounds = vigor_bounds;
end

%% 4. PER-TIME-BIN PCA + LDA + LMS REGRESSION
handPos_x   = cell(nTrials, nDirs);
handPos_y   = cell(nTrials, nDirs);
handPos_len = zeros(nTrials, nDirs);
for k = 1:nDirs
    for n = 1:nTrials
        handPos_x{n,k}   = training_data(n,k).handPos(1,:);
        handPos_y{n,k}   = training_data(n,k).handPos(2,:);
        handPos_len(n,k) = size(training_data(n,k).handPos, 2);
    end
end

lms_epochs = opts.lms_epochs;
lms_lr     = opts.lms_lr;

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

    lda_d     = size(lda_w, 1);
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

    % LMS: per-direction PCA + Widrow-Hoff gradient descent
    for k = 1:nDirs
        cols_k = (k-1)*nTrials+1 : k*nTrials;
        feat_k = feat(:, cols_k);
        mu_k   = mean(feat_k, 2);
        dc_k   = feat_k - mu_k;

        C_k = dc_k' * dc_k;
        [V_k, D_k] = eig(C_k);
        [d_k, si]  = sort(diag(D_k), 'descend');
        V_k        = V_k(:, si);
        ev_k       = cumsum(d_k) / (sum(d_k) + 1e-12);
        nPC_k      = find(ev_k >= opts.pcr_thr, 1);
        if isempty(nPC_k), nPC_k = size(V_k, 2); end
        nPC_k      = max(2, min(nPC_k, nTrials - 1));
        d_safe     = max(d_k(1:nPC_k), 1e-12);

        pca_sc = dc_k * V_k(:, 1:nPC_k) * diag(1./sqrt(d_safe));
        pca_pr = pca_sc' * dc_k;   % [nPC_k x nTrials]

        ti_vec = min(time_ms(bi), handPos_len(:,k)');
        pos_x  = zeros(1, nTrials);
        pos_y  = zeros(1, nTrials);
        for n = 1:nTrials
            pos_x(n) = handPos_x{n,k}(ti_vec(n));
            pos_y(n) = handPos_y{n,k}(ti_vec(n));
        end
        mu_x = mean(pos_x);
        mu_y = mean(pos_y);

        avg_x_v = zeros(1, n_vc);
        avg_y_v = zeros(1, n_vc);
        if n_vc > 1
            bounds_k = modelParameters.vigor_bounds(k, :);
            vig_k    = trial_vigor(k,:);
            for c = 1:n_vc
                if c == 1,      cls_mask = vig_k <= bounds_k(1);
                elseif c==n_vc, cls_mask = vig_k > bounds_k(end);
                else,           cls_mask = vig_k > bounds_k(c-1) & vig_k <= bounds_k(c);
                end
                if any(cls_mask)
                    avg_x_v(c) = mean(pos_x(cls_mask));
                    avg_y_v(c) = mean(pos_y(cls_mask));
                else
                    avg_x_v(c) = mu_x;  avg_y_v(c) = mu_y;
                end
            end
        else
            avg_x_v(1) = mu_x;  avg_y_v(1) = mu_y;
        end

        % Widrow-Hoff LMS: batch gradient descent
        % Convergence requires lr < 2/lambda_max(pca_pr*pca_pr').
        % Normalise by spectral norm (max eigenvalue), not Frobenius norm.
        A = pca_pr * pca_pr';
        lambda_max = max(real(eig(A))) + 1e-12;
        lr = lms_lr / lambda_max;   % guaranteed convergent for lms_lr < 2

        yx = (pos_x - mu_x)';   % [nTrials x 1]
        yy = (pos_y - mu_y)';

        bx = zeros(nPC_k, 1);
        by = zeros(nPC_k, 1);

        for ep = 1:lms_epochs
            bx = bx + lr * pca_pr * (yx - pca_pr' * bx);
            by = by + lr * pca_pr * (yy - pca_pr' * by);
        end

        modelParameters.pcr(k, bi).avg_x   = mu_x;
        modelParameters.pcr(k, bi).avg_y   = mu_y;
        modelParameters.pcr(k, bi).avg_x_v = avg_x_v;
        modelParameters.pcr(k, bi).avg_y_v = avg_y_v;
        modelParameters.pcr(k, bi).mu_feat = mu_k;
        modelParameters.pcr(k, bi).pca_sc  = pca_sc;
        modelParameters.pcr(k, bi).bx      = bx;
        modelParameters.pcr(k, bi).by      = by;
    end
end

%% 5. kNN TRAJECTORY DATA (stored for compatibility)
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

deviations = zeros(nTrials, nDirs);
for k = 1:nDirs
    for n = 1:nTrials
        T_n = dirTrajLen(n, k);
        rel = dirRelTraj{n, k};
        mu  = meanRelTraj(:, 1:T_n, k);
        deviations(n, k) = mean(sqrt(sum((rel - mu).^2, 1)));
    end
end
fallbackThreshold = opts.fallback_mult * mean(deviations(:));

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

modelParameters.dirRelTrajPad     = dirRelTrajPad;
modelParameters.dirTrajLen        = dirTrajLen;
modelParameters.meanRelTraj       = meanRelTraj;
modelParameters.maxT              = maxT;
modelParameters.fallbackThreshold = fallbackThreshold;
modelParameters.kNN               = opts.knn_traj;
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
