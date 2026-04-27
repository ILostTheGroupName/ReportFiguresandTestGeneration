%%% Team Members: Elif, Sam, Ewan, Rhianne, Naoise
%%% BMI Spring 2026

function [x, y, newModelParameters] = KalmanpositionEstimator(test_data, modelParameters)
% KalmanpositionEstimator  Online BMI decoder using a linear Kalman filter.
%
% Direction is classified via LDA on the first call and fixed for the trial
% (direction-specific Kalman dynamics require consistent A and H matrices).
% The steady-state Kalman gain is precomputed at training time.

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
    newModelParameters.kalman_dir = [];
    newModelParameters.kalman_s   = [];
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

%% 2. Feature vector for LDA
bi      = max(1, min(floor((T - start_ms)/bs)+1, numel(modelParameters.class)));
nb_feat = modelParameters.class(bi).nb;
feat    = reshape(rate(:, 1:nb_feat), [], 1);
feat(removed) = [];

%% 3. LDA classification (used once to fix direction)
cls        = modelParameters.class(bi);
feat_c     = feat - cls.mean_firing;
test_proj  = cls.lda_outputs' * feat_c;
diff_lda   = test_proj - cls.lda_centroids;
maha_dists = sum(diff_lda .* (cls.invSw_lda * diff_lda), 1);
[~, direction] = min(maha_dists);

% Fix direction at start of trial — Kalman dynamics are direction-specific
if isempty(newModelParameters.kalman_dir)
    newModelParameters.kalman_dir = direction;
    newModelParameters.kalman_s   = [startPos(1); startPos(2); 0; 0; 1];
end
kdir = newModelParameters.kalman_dir;

%% 4. Kalman predict + update
if call_count == 1
    % Return start position; state already initialised above
    x = startPos(1);
    y = startPos(2);
else
    % Instantaneous firing rate at current bin (remove low-rate neurons)
    keep = setdiff(1:n_neurons, removed);
    z    = rate(keep, nb_all);   % [n_eff x 1]

    kalm   = modelParameters.kalman(kdir);
    s      = newModelParameters.kalman_s;   % [5 x 1]

    % Steady-state Kalman: predict then update with precomputed gain K
    s_pred = kalm.A_aug * s;
    innov  = z - kalm.H_aug * s_pred;
    s_new  = s_pred + kalm.K * innov;
    s_new(5) = 1;  % enforce constant component

    newModelParameters.kalman_s = s_new;
    x = s_new(1);
    y = s_new(2);
end

%% 5. Continuity clamp + output smoothing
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
    a = opts.pos_smooth;
    prev = newModelParameters.prev_xy;
    x = a * x + (1-a) * prev(1);
    y = a * y + (1-a) * prev(2);
end
newModelParameters.prev_xy = [x; y];
end
