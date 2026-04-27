%%% Team Members: Elif, Sam, Ewan, Rhianne, Naoise
%%% BMI Spring 2026

function [x, y, newModelParameters] = MeanpositionEstimator(test_data, modelParameters)
% MeanpositionEstimator  Online BMI decoder using mean-trajectory baseline.
%
% Position step: classify direction, then return stored mean (x,y) position
% for that direction at the current timebin.  No regression is performed.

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

%% 4. Mean position lookup
if call_count == 1
    x = startPos(1);
    y = startPos(2);
else
    x = modelParameters.mean_pos(direction, bi).x;
    y = modelParameters.mean_pos(direction, bi).y;
end

%% 5. Output smoothing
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
