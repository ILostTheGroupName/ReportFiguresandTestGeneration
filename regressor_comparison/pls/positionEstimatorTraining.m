%%% Regressor variant: PLS (Partial Least Squares — components maximise covariance with output)

function modelParameters = positionEstimatorTraining(training_data, opts_override)
%
% Combines the best elements from both team approaches:
%
%   CLASSIFIER — Mahalanobis nearest-centroid in LDA space with Tikhonov
%     1. Spike preprocessing: bin -> sqrt -> causal EMA -> firing rate
%     2. Remove low-rate neurons (< 0.5 spk/s mean)
%     3. Global PCA dimensionality reduction (cumulative variance threshold)
%     4. LDA with Tikhonov (ridge) regularisation on within-class scatter
%     5. Mahalanobis distance to class centroids in LDA space
%
%   REGRESSION — Principal Component Regression (PCR)
%     1. Per-direction PCA on neural features (captures within-class spread)
%     2. Ridge regression from PC scores to hand position residuals
%     3. Mean-trajectory anchor (overall + vigor-stratified)
%     4. kNN trajectory blending as fallback/refinement

[nTrials, nDirs] = size(training_data);
nNeurons = size(training_data(1,1).spikes, 1);


%%  CONFIGURATION
opts = struct( ...
    'bin_size',      20,    ... % spike bin width (ms)
    'alpha',         0.35,  ... % EMA smoothing factor (1=no smoothing)
    'pca_thr',       0.44,  ... % PCA cumulative-variance threshold for LDA input
    'lda_dim',       7,     ... % LDA output dimensionality (max = nDirs-1 = 7)
    'lda_reg',       0.3,   ... % Tikhonov regularisation for LDA within-class scatter
    'start_ms',      320,   ... % classification window / movement onset (ms)
    'pcr_thr',       0.65,  ... % within-direction PCA variance threshold for PCR
    'n_vigor_cls',   3,     ... % vigor classes: 1=off, 2=fast/slow, 3=fast/med/slow
    'pos_smooth',    0.9,   ... % output EMA on decoded pos: 1=off, <1=smoother
    'car',           false, ... % Common Average Referencing
    'knn_traj',      13,    ... % number of kNN neighbours for trajectory blending
    'fallback_mult', 100    ... % fallback threshold = mult * mean_deviation
);
if nargin >= 2 && ~isempty(opts_override)
    for f = fieldnames(opts_override)'
        opts.(f{1}) = opts_override.(f{1});
    end
end

bs       = opts.bin_size;
start_ms = opts.start_ms;

% Common stop time from shortest trial
spike_lengths = cellfun(@(sp) size(sp,2), {training_data.spikes});
min_T = min(spike_lengths);
stop_ms  = floor((min_T - start_ms) / bs) * bs + start_ms;
time_ms  = start_ms:bs:stop_ms;
num_bins = time_ms / bs;

% Save top-level parameters
modelParameters.opts     = opts;
modelParameters.start_ms = start_ms;
modelParameters.stop_ms  = stop_ms;
modelParameters.n_dirs   = nDirs;
modelParameters.nTrials  = nTrials;
modelParameters.nNeurons = nNeurons;
modelParameters.classT   = start_ms;

%%  1. PREPROCESSING
fprintf('[1/5] Preprocessing all trials...\n');
prep = preprocess_trials(training_data, opts);
n_neurons = size(prep(1,1).rate, 1);
modelParameters.n_neurons = n_neurons;

% Remove low-rate neurons
[feat_full, ~] = build_feature_matrix(prep, n_neurons, num_bins(end));
removed = find_low_rate_neurons(feat_full, n_neurons);
modelParameters.removed_neurons = removed;
fprintf('      %d / %d neurons retained\n', n_neurons - numel(removed), n_neurons);

%%  2. INITIAL FIRING RATES (for kNN)
fprintf('[2/5] Computing initial firing rates for kNN...\n');

trialFR = zeros(nNeurons, nTrials, nDirs);
for k = 1:nDirs
    for n = 1:nTrials
        sp   = training_data(n,k).spikes;
        endT = min(start_ms, size(sp, 2));
        trialFR(:, n, k) = mean(sp(:, 1:endT), 2);
    end
end

modelParameters.trialFR = trialFR;

%%  3. VIGOR PRE-COMPUTATION
n_spd_bins = 5;
start_bin  = round(start_ms / bs);

% ---- VECTORISED vigor computation ----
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

%%  4. PER-TIME-BIN PCA + LDA + PCR
fprintf('[3/5] Training %d per-bin PCA+LDA classifiers + PCR models...\n', numel(time_ms));

% ---- PRE-EXTRACT hand positions once (avoid repeated struct access) ----
% handPos_x{n,k}(t) = training_data(n,k).handPos(1,t), etc.
handPos_x = cell(nTrials, nDirs);
handPos_y = cell(nTrials, nDirs);
handPos_len = zeros(nTrials, nDirs);
for k = 1:nDirs
    for n = 1:nTrials
        handPos_x{n,k} = training_data(n,k).handPos(1,:);
        handPos_y{n,k} = training_data(n,k).handPos(2,:);
        handPos_len(n,k) = size(training_data(n,k).handPos, 2);
    end
end

for bi = 1:numel(time_ms)
    nb = num_bins(bi);

    [feat, labels] = build_feature_matrix(prep, n_neurons, nb);
    feat(removed, :) = [];
    n_feat = size(feat, 1);

    % PCA dimensionality reduction
    [score, ~] = pca_reduce(feat, opts.pca_thr);

    % LDA with Tikhonov regularisation
    [lda_out, lda_w] = lda_train(feat, score, labels, opts.lda_dim, nTrials, opts.lda_reg);

    modelParameters.class(bi).nb          = nb;
    modelParameters.class(bi).lda_outputs = lda_out;
    modelParameters.class(bi).mean_firing = mean(feat, 2);
    modelParameters.class(bi).labels      = labels(:)';

    % ---- VECTORISED: per-class centroids + Mahalanobis covariance ----
    lda_d = size(lda_w, 1);
    centroids = zeros(lda_d, nDirs);
    Sw_lda    = zeros(lda_d, lda_d);
    for k = 1:nDirs
        cols_k = (k-1)*nTrials+1 : k*nTrials;
        centroids(:,k) = mean(lda_w(:, cols_k), 2);
    end
    % Vectorised scatter: subtract centroids from all columns at once
    lda_residuals = zeros(lda_d, nTrials * nDirs);
    for k = 1:nDirs
        cols_k = (k-1)*nTrials+1 : k*nTrials;
        lda_residuals(:, cols_k) = lda_w(:, cols_k) - centroids(:,k);
    end
    Sw_lda = (lda_residuals * lda_residuals') / (nTrials * nDirs - nDirs);
    Sw_lda = (1 - opts.lda_reg) * Sw_lda + opts.lda_reg * (trace(Sw_lda)/lda_d) * eye(lda_d);

    modelParameters.class(bi).lda_centroids = centroids;
    modelParameters.class(bi).invSw_lda     = inv(Sw_lda);

    %  PCR: per-direction PCA regression (vectorised inner loops)
    t_ms = time_ms(bi);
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
        pca_pr = pca_sc' * dc_k;

        % ---- VECTORISED position extraction (no inner loop) ----
        ti_vec = min(t_ms, handPos_len(:,k)');   % [1 x nTrials]
        pos_x = zeros(1, nTrials);
        pos_y = zeros(1, nTrials);
        for n = 1:nTrials
            pos_x(n) = handPos_x{n,k}(ti_vec(n));
            pos_y(n) = handPos_y{n,k}(ti_vec(n));
        end
        mu_x = mean(pos_x);
        mu_y = mean(pos_y);

        % ---- VECTORISED vigor-class mean positions ----
        avg_x_v = zeros(1, n_vc);
        avg_y_v = zeros(1, n_vc);
        if n_vc > 1
            bounds_k = modelParameters.vigor_bounds(k, :);
            vig_k = trial_vigor(k,:);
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

        % PLS regression — same nPC_k components as PCR for fair comparison
        % plsregress(X, Y, ncomp): X is [nTrials x nPC], Y is [nTrials x 1]
        [~,~,~,~, beta_x] = plsregress(pca_pr', (pos_x - mu_x)', nPC_k);
        [~,~,~,~, beta_y] = plsregress(pca_pr', (pos_y - mu_y)', nPC_k);
        bx = beta_x(2:end);   % [nPC x 1] weights, excluding intercept
        by = beta_y(2:end);
        bx_offset = beta_x(1);
        by_offset = beta_y(1);

        modelParameters.pcr(k, bi).avg_x   = mu_x;
        modelParameters.pcr(k, bi).avg_y   = mu_y;
        modelParameters.pcr(k, bi).avg_x_v = avg_x_v;
        modelParameters.pcr(k, bi).avg_y_v = avg_y_v;
        modelParameters.pcr(k, bi).mu_feat = mu_k;
        modelParameters.pcr(k, bi).pca_sc  = pca_sc;
        modelParameters.pcr(k, bi).bx        = bx;
        modelParameters.pcr(k, bi).by        = by;
        modelParameters.pcr(k, bi).bx_offset = bx_offset;
        modelParameters.pcr(k, bi).by_offset = by_offset;
    end
end

%%  5. kNN TRAJECTORY DATA (fallback / blending)
fprintf('[4/5] Storing kNN trajectory data...\n');

dirTrajLen = zeros(nTrials, nDirs);
for k = 1:nDirs
    for n = 1:nTrials
        dirTrajLen(n, k) = size(training_data(n,k).spikes, 2);
    end
end
maxT = max(dirTrajLen(:));

% ---- VECTORISED: build relative trajectories + mean in one pass ----
% Pre-allocate 3D arrays instead of cell array for mean computation
sumRelTraj = zeros(2, maxT, nDirs);
cntTraj    = zeros(maxT, nDirs);
dirRelTraj = cell(nTrials, nDirs);

for k = 1:nDirs
    for n = 1:nTrials
        T      = dirTrajLen(n, k);
        pos    = training_data(n,k).handPos(1:2, 1:T);
        rel    = pos - pos(:, 1);             % bsxfun-free broadcast
        dirRelTraj{n, k} = rel;
        sumRelTraj(:, 1:T, k) = sumRelTraj(:, 1:T, k) + rel;
        cntTraj(1:T, k)       = cntTraj(1:T, k) + 1;
    end
end

% ---- VECTORISED mean trajectory: element-wise divide (no loop) ----
cntTraj(cntTraj == 0) = 1;                       % avoid division by zero
meanRelTraj = sumRelTraj ./ reshape(cntTraj, 1, maxT, nDirs);

% ---- VECTORISED deviation computation ----
deviations = zeros(nTrials, nDirs);
for k = 1:nDirs
    for n = 1:nTrials
        T   = dirTrajLen(n, k);
        rel = dirRelTraj{n, k};
        mu  = meanRelTraj(:, 1:T, k);
        % sqrt(sum(...,1)) + mean is already vectorised per-trial
        deviations(n, k) = mean(sqrt(sum((rel - mu).^2, 1)));
    end
end
fallbackThreshold = opts.fallback_mult * mean(deviations(:));

% Precompute padded 4D trajectory array — avoids cell-array overhead in estimator
% Layout: [2 x maxT x nTrials x nDirs], short trials padded with last position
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

% Neuron selection index (for auxiliary estimators)
selected_neurons = [1,2,3,4,6,7,8,9,10,11,12,13,14,15,16,17,19,20,21,22,...
    24,25,26,27,28,29,30,31,32,33,34,35,36,37,40,41,42,43,44,45,46,48,51,...
    52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,69,71,72,73,74,75,77,...
    78,80,81,82,85,86,87,88,89,90,91,92,94,96,97,98];
modelParameters.selected_neurons = selected_neurons;

fprintf('[5/5] Done.\n');
end

%%  LOCAL FUNCTIONS

%  Preprocessing (VECTORISED binning via reshape+sum) 
function prep = preprocess_trials(data, opts)
[n_trials, n_dirs] = size(data);
bs    = opts.bin_size;
alpha = opts.alpha;
do_car = opts.car;

spike_lengths = cellfun(@(sp) size(sp,2), {data.spikes});
max_T = max(spike_lengths);

% Pre-allocate output struct array
prep(n_trials, n_dirs) = struct('rate', []);

for k = 1:n_dirs
    for n = 1:n_trials
        sp = data(n,k).spikes;
        sp(isnan(sp)) = 0;

        nNeur = size(sp, 1);
        T_raw = size(sp, 2);

        % Pad to max_T
        if T_raw < max_T
            sp(:, T_raw+1:max_T) = 0;
        end

        % ---- VECTORISED binning via reshape ----
        nb = floor(max_T / bs);
        sp_trunc = sp(:, 1:nb*bs);                        % trim to exact multiple
        binned = squeeze(sum(reshape(sp_trunc, nNeur, bs, nb), 2));  % [nNeur x nb]
        binned = sqrt(binned);

        % ---- VECTORISED EMA via filter() ----
        % EMA: y(t) = alpha*x(t) + (1-alpha)*y(t-1)
        % This is an IIR filter: b = alpha, a = [1, -(1-alpha)]
        ema = filter(alpha, [1, -(1-alpha)], binned, [], 2);

        rate = ema / (bs / 1000);

        if do_car
            rate = rate - mean(rate, 1);
        end

        prep(n,k).rate = rate;
    end
end
end

%  Feature matrix (VECTORISED inner bin loop via reshape) 
function [feat, labels] = build_feature_matrix(prep, n_neurons, nb)
[n_trials, n_dirs] = size(prep);
n_cols = n_trials * n_dirs;
feat   = zeros(n_neurons * nb, n_cols);
labels = zeros(n_cols, 1);
for k = 1:n_dirs
    for n = 1:n_trials
        col = (k-1)*n_trials + n;
        % ---- VECTORISED: reshape columns directly instead of per-bin loop ----
        rate_block = prep(n,k).rate(:, 1:nb);     % [n_neurons x nb]
        feat(:, col) = rate_block(:);              % column-major = correct order
        labels(col) = k;
    end
end
end

%  Low-rate neuron removal 
function bad = find_low_rate_neurons(feat, n_neurons)
mu_per_neuron = mean(reshape(feat, n_neurons, []), 2);
bad = find(mu_per_neuron < 0.5)';
end

%  PCA dimensionality reduction 
function [score, nPC] = pca_reduce(data, thr)
dc   = data - mean(data, 2);
G    = dc' * dc;
[V, D]   = eig(G);
[d, si]  = sort(diag(D), 'descend');
V        = V(:, si);
frac     = d / (sum(d) + 1e-12);
nPC      = find(cumsum(frac) >= thr, 1);
if isempty(nPC), nPC = size(V, 2); end
d_reg    = max(d(1:nPC), 1e-12);
score    = dc * V(:, 1:nPC) * diag(1 ./ sqrt(d_reg));
end

%  LDA with Tikhonov regularisation 
function [outputs, weights] = lda_train(data, score, labels, lda_dim, n_per_cls, lda_reg)
if nargin < 6, lda_reg = 0; end
n_dirs = max(labels);
n_pc   = size(score, 2);
mu     = mean(data, 2);

Z  = score' * (data - mu);
Zk = reshape(Z, n_pc, n_per_cls, n_dirs);
mk = squeeze(mean(Zk, 2));
mu_z = mean(Z, 2);

Zc = Zk - reshape(mk, n_pc, 1, n_dirs);
Zc = reshape(Zc, n_pc, []);
SW = Zc * Zc';

% Tikhonov: SW_reg = (1-lambda)*SW + lambda*(trace(SW)/p)*I
if lda_reg > 0
    SW = (1 - lda_reg) * SW + lda_reg * (trace(SW)/n_pc) * eye(n_pc);
end

D  = mk - mu_z;
SB = n_per_cls * (D * D');

[V, E] = eig(pinv(SW) * SB);
[~, si] = sort(diag(E), 'descend');
n_ld   = min(lda_dim, size(V, 2));
W      = V(:, si(1:n_ld));

outputs = score * W;
weights = W' * Z;
end