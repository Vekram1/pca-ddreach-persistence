function tests = test_quantile_surrogate_loss
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
testCase.TestData.oldPath = path;
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'matlab'));
end

function teardownOnce(testCase)
path(testCase.TestData.oldPath);
end

function testMatchesHandComputedWeightedMaximumAndPinball(testCase)
% Two samples, with weighted max errors 2 and 8 on either side of q=3.
[loss, terms] = quantile_surrogate_loss(zeros(2,2),[1,4;2,0],[2;1],3,0.9,10);
verifyEqual(testCase,loss,50.5,'AbsTol',1e-12);
verifyEqual(testCase,terms.residuals,[2,8]);
verifyEqual(testCase,terms.pinball,4.6,'AbsTol',1e-12);
verifyEqual(testCase,terms.width,4.5,'AbsTol',1e-12);
end

function testPinballUsesSumOverBatchWithOneWidthPenalty(testCase)
[one,a] = quantile_surrogate_loss(zeros(2,2),[1,4;2,0],[2;1],3,0.9,10);
[twice,b] = quantile_surrogate_loss(zeros(2,4),[1,4,1,4;2,0,2,0],[2;1],3,0.9,10);
verifyEqual(testCase,b.pinball,2*a.pinball,'AbsTol',1e-12);
verifyEqual(testCase,b.width,a.width);
verifyEqual(testCase,twice,2*one-a.width,'AbsTol',1e-12);
end

function testPerfectPredictionHasZeroLossAtZeroQuantile(testCase)
[loss,terms] = quantile_surrogate_loss([1,2;3,4],[1,2;3,4],[1;2],0,0.9999,1e6);
verifyEqual(testCase,loss,0);
verifyEqual(testCase,terms.residuals,[0,0]);
end

function testRejectsMismatchedShapesAndEmptyBatches(testCase)
verifyError(testCase,@() quantile_surrogate_loss(zeros(2,2),zeros(2,3),[1;1],1,0.9,10), ...
    'quantile:ShapeMismatch');
verifyError(testCase,@() quantile_surrogate_loss(zeros(2,2),zeros(2,2),1,1,0.9,10), ...
    'quantile:ShapeMismatch');
verifyError(testCase,@() quantile_surrogate_loss(zeros(2,0),zeros(2,0),[1;1],1,0.9,10), ...
    'quantile:EmptyBatch');
end
