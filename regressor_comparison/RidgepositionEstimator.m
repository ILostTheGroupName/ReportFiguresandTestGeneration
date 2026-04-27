%%% Regressor variant: Ridge — global PCA projection + Tikhonov ridge.

function [x, y, newModelParameters] = RidgepositionEstimator(test_data, modelParameters)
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

%%  4. Position estimation: Ridge (global PCA projection)
pcr_m      = modelParameters.pcr(direction, bi);
cls_bi     = modelParameters.class(bi);
feat_dev   = feat - cls_bi.mu_feat_g;
pca_proj   = cls_bi.W_g' * feat_dev;   % global projection, not per-direction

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

%%  5. Output
if call_count == 1
    x = startPos(1);
    y = startPos(2);
else
    x = pcr_x;
    y = pcr_y;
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