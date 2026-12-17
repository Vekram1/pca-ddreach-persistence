function [loss, terms] = quantile_surrogate_loss(predicted, target, alpha, q, delta, penalty)
%QUANTILE_SURROGATE_LOSS Evaluate the 2024 surrogate-training objective.
% Numeric reference evaluator; inputs are coordinates x batch samples.
% Training uses a separate q and alpha vector for each segment network.
arguments
    predicted (:,:) double {mustBeFinite}
    target (:,:) double {mustBeFinite}
    alpha (:,1) double {mustBePositive,mustBeFinite}
    q (1,1) double {mustBeNonnegative,mustBeFinite}
    delta (1,1) double {mustBeFinite,mustBeGreaterThan(delta,0),mustBeLessThan(delta,1)}
    penalty (1,1) double {mustBePositive,mustBeFinite}
end
if ~isequal(size(predicted),size(target)) || size(predicted,1)~=numel(alpha)
    error('quantile:ShapeMismatch','Predictions and targets must match, with one alpha per coordinate.');
end
if isempty(predicted)
    error('quantile:EmptyBatch','The loss requires a nonempty batch.');
end
residuals = max(alpha.*abs(target-predicted),[],1);
pinball = sum(delta*max(residuals-q,0)+(1-delta)*max(q-residuals,0));
width = q*sum(1./alpha);
loss = penalty*pinball+width;
terms = struct('residuals',residuals,'pinball',pinball,'width',width);
end
