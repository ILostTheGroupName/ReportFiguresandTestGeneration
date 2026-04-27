%%% Regressor variant: PCR (PCA dimensionality reduction + Tikhonov ridge — submitted decoder)

function [x, y, newModelParameters] = positionEstimator(test_data, modelParameters)
% positionEstimator  Online BMI decoder — called every 20 ms by the harness.
%
% Integrated classifier + regression pipeline:
%
%   CLASSIFIER:
%     - Mahalanobis nearest-centroid in LDA space (Tikhonov-regularised)
%     - Direction momentum (mode of last 3 predictions)
%
%   REGRESSION:
%     - Primary: PCR (mean-trajectory anchor + PCA regression correction)
%     - Fallback: kNN trajectory blending when PCR deviates from mean

newModelParameters = modelParameters;
%fprintf('Lalalalal');
opts      = modelParameters.opts;
bs        = opts.bin_size;
start_ms  = modelParameters.start_ms;
n_neurons = modelParameters.n_neurons;
removed   = modelParameters.removed_neurons;
n_dirs    = modelParameters.n_dirs;
maxT      = modelParameters.maxT;
nTrials   = modelParameters.nTrials;

spikes   = test_data.spikes;
T        = size(spikes, 2);
nb_all   = floor(T / bs);
startPos = test_data.startHandPos;

%%  Per-trial state reset 
first_call = isempty(test_data.decodedHandPos);
if first_call
    newModelParameters.dir_hist   = [];
    newModelParameters.prev_xy    = startPos(:);
    newModelParameters.currentDir = [];
    newModelParameters.nnIdx      = [];
    newModelParameters.nnW        = [];
    newModelParameters.call_count = 0;
    newModelParameters.rate       = zeros(n_neurons, 0);
    newModelParameters.ema_zf     = zeros(1, n_neurons);
    newModelParameters.nb_prev    = 0;
end
newModelParameters.call_count = newModelParameters.call_count + 1;
call_count = newModelParameters.call_count;

%%  1. Preprocess: bin -> sqrt -> EMA -> firing rate (incremental)
% Only processes new bins each call — O(1) instead of O(nb_all)
alpha   = opts.alpha;
nb_prev = newModelParameters.nb_prev;
nb_new  = nb_all - nb_prev;

if nb_new > 0
    sp_new     = spikes(:, nb_prev*bs+1 : nb_all*bs);
    binned_new = sqrt(squeeze(sum(reshape(sp_new, n_neurons, bs, nb_new), 2)));
    [rate_new, zf] = filter(alpha, [1, -(1-alpha)], binned_new, newModelParameters.ema_zf, 2);
    rate_new = rate_new / (bs/1000);
    if opts.car
        rate_new = rate_new - mean(rate_new, 1);
    end
    rate = [newModelParameters.rate, rate_new];
    newModelParameters.rate    = rate;
    newModelParameters.ema_zf  = zf;
    newModelParameters.nb_prev = nb_all;
else
    rate = newModelParameters.rate;
end

%%  2. Build feature vector for LDA classification 
bi      = floor((T - start_ms) / bs) + 1;
bi      = max(1, min(bi, numel(modelParameters.class)));
nb_feat = modelParameters.class(bi).nb;

feat = reshape(rate(:, 1:nb_feat), [], 1);
feat(removed) = [];

%%  3. Direction classification 
% Cache struct dereference — one lookup instead of many
cls = modelParameters.class(bi);

% Project into LDA space
feat_c = feat - cls.mean_firing;
test_proj = cls.lda_outputs' * feat_c;

%  3a. Mahalanobis nearest-centroid in LDA space 
diff = test_proj - cls.lda_centroids;
maha_dists = sum(diff .* (cls.invSw_lda * diff), 1);
[~, direction] = min(maha_dists);

%%  Direction momentum
% if isempty(newModelParameters.dir_hist)
%     newModelParameters.dir_hist = [direction, direction, direction];
% end
% newModelParameters.dir_hist = [newModelParameters.dir_hist(2:end), direction];
% direction = mode(newModelParameters.dir_hist);
newModelParameters.currentDir = direction;

%%  4. Position estimation: PCR 
pcr_m    = modelParameters.pcr(direction, bi);
feat_dev = feat - pcr_m.mu_feat;
pca_proj = pcr_m.pca_sc' * feat_dev;

% Vigor-stratified anchor
n_vc = numel(pcr_m.avg_x_v);
if n_vc > 1 && isfield(modelParameters, 'vigor_bounds')
    n_spd_bins = 5;
    start_bin  = round(start_ms / bs);
    bins_v     = start_bin+1 : min(start_bin + n_spd_bins, nb_all);
    if ~isempty(bins_v)
        test_vigor = mean(rate(:, bins_v), 'all');
        bounds     = modelParameters.vigor_bounds(direction, :);
        vigor_cls  = sum(test_vigor > bounds) + 1;
        anchor_x   = pcr_m.avg_x_v(vigor_cls);
        anchor_y   = pcr_m.avg_y_v(vigor_cls);
    else
        anchor_x = pcr_m.avg_x;
        anchor_y = pcr_m.avg_y;
    end
else
    anchor_x = pcr_m.avg_x;
    anchor_y = pcr_m.avg_y;
end

% PCR position = anchor + regression correction
% OPTIMISED: single dot product instead of full matrix multiply
pcr_x = (pca_proj' * pcr_m.bx) + anchor_x;
pcr_y = (pca_proj' * pcr_m.by) + anchor_y;

%%  5. kNN trajectory blending (fallback) 
if first_call
    kNN = modelParameters.kNN;
    currentFR = mean(spikes(:, 1:min(start_ms, T)), 2);

    % VECTORISED: all trial distances at once via matrix operation
    trialFR_dir = modelParameters.trialFR(:, :, direction);  % [nNeurons x nTrials]
    diff_traj = currentFR - trialFR_dir;                     % [nNeurons x nTrials]
    dists_traj = sum(diff_traj .* diff_traj, 1);             % [1 x nTrials]

    [sortD, sortI] = sort(dists_traj);
    k = min(kNN, nTrials);
    nnIdx = sortI(1:k)';
    nnW   = 1 ./ (sortD(1:k)' + 1e-10);
    nnW   = nnW / sum(nnW);

    newModelParameters.nnIdx = nnIdx;
    newModelParameters.nnW   = nnW;
else
    nnIdx = modelParameters.nnIdx;
    nnW   = modelParameters.nnW;
end

% Vectorised kNN trajectory lookup via linear indexing into padded 4D array
dirTrajLen = modelParameters.dirTrajLen;
lookupTs   = min(T, dirTrajLen(nnIdx, direction));           % [k x 1]
base       = 2*(lookupTs-1) + 2*maxT*(nnIdx-1) + 2*maxT*nTrials*(direction-1);
pad        = modelParameters.dirRelTrajPad;
endpts     = [pad(base+1)'; pad(base+2)'];                   % [2 x k]
predRelPos = endpts * nnW;

% Fallback blend toward mean trajectory if kNN prediction deviates
lookupT    = min(T, maxT);
meanRelPos = modelParameters.meanRelTraj(:, lookupT, direction);
deviation  = norm(predRelPos - meanRelPos);

if deviation > modelParameters.fallbackThreshold
    blendAlpha = min(1, (deviation - modelParameters.fallbackThreshold) / modelParameters.fallbackThreshold);
    predRelPos = (1 - blendAlpha) * predRelPos + blendAlpha * meanRelPos;
end

knn_x = startPos(1) + predRelPos(1);
knn_y = startPos(2) + predRelPos(2);

%%  6. Blend PCR and kNN estimates 
if call_count == 1
    x = startPos(1);
    y = startPos(2);
elseif call_count == 2
    x = knn_x;
    y = knn_y;
else
    x = 0.7 * pcr_x + 0.3 * knn_x;
    y = 0.7 * pcr_y + 0.3 * knn_y;
end

%  Continuity clamp 
if call_count > 1
    prev_xy = newModelParameters.prev_xy;
    dx = x - prev_xy(1);
    dy = y - prev_xy(2);
    jump = sqrt(dx*dx + dy*dy);
    if jump > 25   % max mm per 20ms step
        scale = 25 / jump;
        x = prev_xy(1) + scale * dx;
        y = prev_xy(2) + scale * dy;
    end
end

%%  7. Output EMA smoothing (optional) 
if opts.pos_smooth < 1
    a = opts.pos_smooth;
    prev = newModelParameters.prev_xy;
    x = a * x + (1-a) * prev(1);
    y = a * y + (1-a) * prev(2);
end
newModelParameters.prev_xy = [x; y];

end