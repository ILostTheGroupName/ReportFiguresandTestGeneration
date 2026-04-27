%%% Team Members: Elif, Sam, Ewan, Rhianne, Naoise
%%% BMI Spring 2026

function [x, y, newModelParameters] = LassopositionEstimator(test_data, modelParameters)
% LassopositionEstimator  Online BMI decoder using Lasso regression.
%
% Position step: identical to PCR estimator — per-direction PCA projection
% followed by linear regression using stored bx/by weights.  The only
% difference from PCR is that bx/by were fit with L1 (Lasso) regularisation
% during training rather than Tikhonov ridge.

newModelParameters = modelParameters;
opts      = modelParameters.opts;
bs        = opts.bin_size;
start_ms  = modelParameters.start_ms;
n_neurons = modelParameters.n_neurons;
removed   = modelParameters.removed_neurons;

spikes   = test_data.spikes;
T        = size(spikes, 2);
nb_all   = floor(T / bs);
startPos = test_data.startHandPos;

%% Per-trial state reset
first_call = isempty(test_data.decodedHandPos);
if first_call
    newModelParameters.prev_xy    = startPos(:);
    newModelParameters.call_count = 0;
    newModelParameters.rate       = zeros(n_neurons, 0);
    newModelParameters.ema_zf     = zeros(1, n_neurons);
    newModelParameters.nb_prev    = 0;
end
newModelParameters.call_count = newModelParameters.call_count + 1;
call_count = newModelParameters.call_count;

%% 1. Incremental preprocessing
alpha   = opts.alpha;
nb_prev = newModelParameters.nb_prev;
nb_new  = nb_all - nb_prev;

if nb_new > 0
    sp_new     = spikes(:, nb_prev*bs+1 : nb_all*bs);
    binned_new = sqrt(squeeze(sum(reshape(sp_new, n_neurons, bs, nb_new), 2)));
    if nb_new == 1, binned_new = binned_new(:); end
    [rate_new, zf] = filter(alpha, [1, -(1-alpha)], binned_new, newModelParameters.ema_zf, 2);
    rate_new = rate_new / (bs/1000);
    rate = [newModelParameters.rate, rate_new];
    newModelParameters.rate    = rate;
    newModelParameters.ema_zf  = zf;
    newModelParameters.nb_prev = nb_all;
else
    rate = newModelParameters.rate;
end

%% 2. Feature vector for LDA
bi      = max(1, min(floor((T - start_ms)/bs)+1, numel(modelParameters.class)));
nb_feat = modelParameters.class(bi).nb;
feat    = reshape(rate(:, 1:nb_feat), [], 1);
feat(removed) = [];

%% 3. LDA classification
cls        = modelParameters.class(bi);
feat_c     = feat - cls.mean_firing;
test_proj  = cls.lda_outputs' * feat_c;
diff       = test_proj - cls.lda_centroids;
maha_dists = sum(diff .* (cls.invSw_lda * diff), 1);
[~, direction] = min(maha_dists);

%% 4. Lasso regression position estimation (same inference path as PCR)
pcr_m    = modelParameters.pcr(direction, bi);
feat_dev = feat - pcr_m.mu_feat;
pca_proj = pcr_m.pca_sc' * feat_dev;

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

x_est = (pca_proj' * pcr_m.bx) + anchor_x;
y_est = (pca_proj' * pcr_m.by) + anchor_y;

%% 5. Output
if call_count == 1
    x = startPos(1);
    y = startPos(2);
else
    x = x_est;
    y = y_est;
end

%% 7. Output smoothing
if call_count > 1
    prev_xy = newModelParameters.prev_xy;
    dx = x - prev_xy(1);
    dy = y - prev_xy(2);
    jump = sqrt(dx^2 + dy^2);
    if jump > 25
        scale = 25 / jump;
        x = prev_xy(1) + scale * dx;
        y = prev_xy(2) + scale * dy;
    end
end
if opts.pos_smooth < 1
    x = opts.pos_smooth * x + (1 - opts.pos_smooth) * newModelParameters.prev_xy(1);
    y = opts.pos_smooth * y + (1 - opts.pos_smooth) * newModelParameters.prev_xy(2);
end
newModelParameters.prev_xy = [x; y];
end
