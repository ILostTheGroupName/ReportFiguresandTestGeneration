%%% Team Members: Elif, Sam, Ewan, Rhianne, Naoise
%%% BMI Spring 2026

function [x, y, newModelParameters] = kNNpositionEstimator(test_data, modelParameters)
% kNNpositionEstimator  Online BMI decoder using pure kNN trajectory following.
%
% Position step: find k nearest training trials in firing-rate space for the
% classified direction; at each timestep return weighted-average position of
% those k neighbours' stored trajectories at time T.  No regression.

newModelParameters = modelParameters;
opts      = modelParameters.opts;
bs        = opts.bin_size;
start_ms  = modelParameters.start_ms;
n_neurons = modelParameters.n_neurons;
removed   = modelParameters.removed_neurons;
maxT      = modelParameters.maxT;
nTrials   = modelParameters.nTrials;

spikes   = test_data.spikes;
T        = size(spikes, 2);
nb_all   = floor(T / bs);
startPos = test_data.startHandPos;

%% Per-trial state reset
first_call = isempty(test_data.decodedHandPos);
if first_call
    newModelParameters.prev_xy    = startPos(:);
    newModelParameters.nnIdx      = [];
    newModelParameters.nnW        = [];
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

%% 4. kNN: find nearest neighbours on first call
if first_call
    kNN = modelParameters.kNN;
    currentFR   = mean(spikes(:, 1:min(start_ms, T)), 2);
    trialFR_dir = modelParameters.trialFR(:, :, direction);
    diff_traj   = currentFR - trialFR_dir;
    dists_traj  = sum(diff_traj .* diff_traj, 1);
    [sortD, sortI] = sort(dists_traj);
    k    = min(kNN, nTrials);
    nnIdx = sortI(1:k)';
    nnW   = 1 ./ (sortD(1:k)' + 1e-10);
    nnW   = nnW / sum(nnW);
    newModelParameters.nnIdx = nnIdx;
    newModelParameters.nnW   = nnW;
else
    nnIdx = newModelParameters.nnIdx;
    nnW   = newModelParameters.nnW;
end

%% 5. kNN trajectory lookup — pure position estimate
dirTrajLen = modelParameters.dirTrajLen;
lookupTs   = min(T, dirTrajLen(nnIdx, direction));
base       = 2*(lookupTs-1) + 2*maxT*(nnIdx-1) + 2*maxT*nTrials*(direction-1);
pad        = modelParameters.dirRelTrajPad;
endpts     = [pad(base+1)'; pad(base+2)'];
predRelPos = endpts * nnW;

x = startPos(1) + predRelPos(1);
y = startPos(2) + predRelPos(2);

% On first call, return start position
if call_count == 1
    x = startPos(1);
    y = startPos(2);
end

%% 6. Output smoothing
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
