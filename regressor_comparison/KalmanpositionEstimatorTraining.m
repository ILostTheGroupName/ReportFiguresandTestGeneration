%%% Team Members: Elif, Sam, Ewan, Rhianne, Naoise
%%% BMI Spring 2026

function modelParameters = KalmanpositionEstimatorTraining(training_data, opts_override)
% KalmanpositionEstimatorTraining
%
% Pipeline:
%   1. Same spike preprocessing + LDA classifier as PCR
%   2. Per-direction linear Kalman filter:
%        State:       s = [x; y; vx; vy; 1]  (augmented for intercept)
%        Transition:  s_{t+1} = A * s_t + w,  w ~ N(0,Q)
%        Observation: z_t = H * s_t + v,      v ~ N(0,R)
%        where z_t = instantaneous firing rates (not history)
%   3. Steady-state Kalman gain K precomputed via Riccati iteration.

[nTrials, nDirs] = size(training_data);
nNeurons = size(training_data(1,1).spikes, 1);

%% CONFIG
opts = struct( ...
    'bin_size',    20,    ...
    'alpha',       0.35,  ...
    'pca_thr',     0.44,  ...
    'lda_dim',     7,     ...
    'lda_reg',     0.3,   ...
    'start_ms',    320,   ...
    'pos_smooth',  0.9,   ...
    'car',         false  ...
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
time_ms  = start_ms : bs : stop_ms;
num_bins = time_ms / bs;

modelParameters.opts     = opts;
modelParameters.start_ms = start_ms;
modelParameters.stop_ms  = stop_ms;
modelParameters.n_dirs   = nDirs;
modelParameters.nTrials  = nTrials;
modelParameters.nNeurons = nNeurons;

%% 1. PREPROCESSING
prep = preprocess_trials(training_data, opts);
n_neurons = size(prep(1,1).rate, 1);
modelParameters.n_neurons = n_neurons;

[feat_full, ~] = build_feature_matrix(prep, n_neurons, num_bins(end));
removed = find_low_rate_neurons(feat_full, n_neurons);
modelParameters.removed_neurons = removed;

keep  = setdiff(1:n_neurons, removed);
n_eff = numel(keep);

%% 2. PER-TIMEBIN LDA (same as PCR — needed by estimator classifier)
for bi = 1:numel(time_ms)
    nb = num_bins(bi);
    [feat, labels] = build_feature_matrix(prep, n_neurons, nb);
    feat(removed, :) = [];

    [score, ~] = pca_reduce(feat, opts.pca_thr);
    [lda_out, lda_w] = lda_train(feat, score, labels, opts.lda_dim, nTrials, opts.lda_reg);

    modelParameters.class(bi).nb          = nb;
    modelParameters.class(bi).lda_outputs = lda_out;
    modelParameters.class(bi).mean_firing = mean(feat, 2);

    lda_d     = size(lda_w, 1);
    centroids = zeros(lda_d, nDirs);
    lda_res   = zeros(lda_d, nTrials * nDirs);
    for k = 1:nDirs
        cols_k = (k-1)*nTrials+1 : k*nTrials;
        centroids(:,k)     = mean(lda_w(:, cols_k), 2);
        lda_res(:, cols_k) = lda_w(:, cols_k) - centroids(:, k);
    end
    Sw = (lda_res * lda_res') / (nTrials * nDirs - nDirs);
    Sw = (1 - opts.lda_reg) * Sw + opts.lda_reg * (trace(Sw)/lda_d) * eye(lda_d);

    modelParameters.class(bi).lda_centroids = centroids;
    modelParameters.class(bi).invSw_lda     = inv(Sw);
end

%% 3. PER-DIRECTION KALMAN MODEL
T_bins = numel(time_ms);

for k = 1:nDirs
    % Collect state [x; y; vx; vy] and instantaneous observation z per timebin
    S_all = zeros(4, nTrials * T_bins);
    Z_all = zeros(n_eff, nTrials * T_bins);

    % Consecutive state pairs for transition model (within trials only)
    S1 = zeros(4, nTrials * (T_bins - 1));
    S2 = zeros(4, nTrials * (T_bins - 1));

    col  = 0;
    col2 = 0;
    for n = 1:nTrials
        hp   = training_data(n,k).handPos;
        T_hp = size(hp, 2);

        s_seq = zeros(4, T_bins);
        for bi = 1:T_bins
            t_ms = time_ms(bi);
            ti   = min(t_ms, T_hp);

            s_seq(1:2, bi) = hp(1:2, ti);

            % Velocity via central difference (mm/ms)
            ti_p = min(ti + bs, T_hp);
            ti_m = max(ti - bs, 1);
            dt   = ti_p - ti_m;
            if dt > 0
                s_seq(3:4, bi) = (hp(1:2, ti_p) - hp(1:2, ti_m)) / dt;
            end

            % Instantaneous firing rate (only current bin)
            r = prep(n,k).rate(keep, num_bins(bi));

            col = col + 1;
            S_all(:, col) = s_seq(:, bi);
            Z_all(:, col) = r;
        end

        % Consecutive pairs (avoid boundary between trials)
        for bi = 1:T_bins-1
            col2 = col2 + 1;
            S1(:, col2) = s_seq(:, bi);
            S2(:, col2) = s_seq(:, bi+1);
        end
    end
    S_all = S_all(:, 1:col);
    Z_all = Z_all(:, 1:col);
    S1    = S1(:, 1:col2);
    S2    = S2(:, 1:col2);

    % ---- Observation model: z = H_aug * [s; 1]  →  H_aug is [n_eff x 5]
    S_aug = [S_all; ones(1, col)];
    reg_H = 1e-6 * eye(5);
    H_aug = (Z_all * S_aug') / (S_aug * S_aug' + reg_H);
    resid_z = Z_all - H_aug * S_aug;
    R_k = (resid_z * resid_z') / (col - 1) + 1e-3 * eye(n_eff);

    % ---- Transition model: s_{t+1} = A4 * s_t
    reg_A = 1e-6 * eye(4);
    A4    = (S2 * S1') / (S1 * S1' + reg_A);
    resid_s = S2 - A4 * S1;
    Q_k  = (resid_s * resid_s') / (col2 - 1) + 1e-4 * eye(4);

    % Augmented (constant component)
    A_aug = [A4, zeros(4,1); zeros(1,4), 1];  % [5 x 5]
    Q_aug = blkdiag(Q_k, 0);                   % [5 x 5]

    % ---- Steady-state Kalman gain via Riccati iteration
    P = eye(5) * 1e6;
    K = zeros(5, n_eff);
    for iter = 1:500
        P_pred  = A_aug * P * A_aug' + Q_aug;
        S_innov = H_aug * P_pred * H_aug' + R_k;
        K_new   = (P_pred * H_aug') / S_innov;
        P       = (eye(5) - K_new * H_aug) * P_pred;
        P       = (P + P') / 2;  % enforce symmetry
        if norm(K_new - K, 'fro') < 1e-10 * (norm(K_new, 'fro') + 1e-12)
            K = K_new;
            break
        end
        K = K_new;
    end

    % Mean position per direction as initial position prior
    mu_pos = mean(S_all(1:2, :), 2);

    modelParameters.kalman(k).A_aug = A_aug;
    modelParameters.kalman(k).H_aug = H_aug;
    modelParameters.kalman(k).K     = K;      % [5 x n_eff] steady-state gain
    modelParameters.kalman(k).mu_pos = mu_pos;
end
end


%% ── LOCAL FUNCTIONS (same as PCR) ────────────────────────────────────────

function prep = preprocess_trials(data, opts)
[n_trials, n_dirs] = size(data);
bs     = opts.bin_size;
alpha  = opts.alpha;
do_car = opts.car;
spike_lengths = cellfun(@(sp) size(sp,2), {data.spikes});
max_T  = max(spike_lengths);
prep(n_trials, n_dirs) = struct('rate', []);
for k = 1:n_dirs
    for n = 1:n_trials
        sp = data(n,k).spikes;
        sp(isnan(sp)) = 0;
        nNeur  = size(sp, 1);
        T_raw  = size(sp, 2);
        if T_raw < max_T, sp(:, T_raw+1:max_T) = 0; end
        nb       = floor(max_T / bs);
        sp_tr    = sp(:, 1:nb*bs);
        binned   = squeeze(sum(reshape(sp_tr, nNeur, bs, nb), 2));
        binned   = sqrt(binned);
        ema      = filter(alpha, [1, -(1-alpha)], binned, [], 2);
        rate     = ema / (bs / 1000);
        if do_car, rate = rate - mean(rate, 1); end
        prep(n,k).rate = rate;
    end
end
end

function [feat, labels] = build_feature_matrix(prep, n_neurons, nb)
[n_trials, n_dirs] = size(prep);
feat   = zeros(n_neurons * nb, n_trials * n_dirs);
labels = zeros(n_trials * n_dirs, 1);
for k = 1:n_dirs
    for n = 1:n_trials
        col = (k-1)*n_trials + n;
        feat(:, col) = prep(n,k).rate(:, 1:nb);
        labels(col)  = k;
    end
end
end

function bad = find_low_rate_neurons(feat, n_neurons)
mu = mean(reshape(feat, n_neurons, []), 2);
bad = find(mu < 0.5)';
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
Z      = score' * (data - mu);
Zk     = reshape(Z, n_pc, n_per_cls, n_dirs);
mk     = squeeze(mean(Zk, 2));
mu_z   = mean(Z, 2);
Zc     = Zk - reshape(mk, n_pc, 1, n_dirs);
Zc     = reshape(Zc, n_pc, []);
SW     = Zc * Zc';
if lda_reg > 0
    SW = (1-lda_reg)*SW + lda_reg*(trace(SW)/n_pc)*eye(n_pc);
end
D      = mk - mu_z;
SB     = n_per_cls * (D * D');
[V, E] = eig(pinv(SW) * SB);
[~,si] = sort(diag(E), 'descend');
n_ld   = min(lda_dim, size(V, 2));
W      = V(:, si(1:n_ld));
outputs = score * W;
weights = W' * Z;
end
