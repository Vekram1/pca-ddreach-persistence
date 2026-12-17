function tests = test_exact_surrogate_star_reach
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
root = fileparts(fileparts(mfilename('fullpath')));
testCase.TestData.previousPath = path;
addpath(fullfile(root,'matlab'),fullfile(root,'third_party','nnv'));
end

function testExactUnionPreservesBothAbsoluteValueBranches(testCase)
net = struct('W1',[1;-1],'b1',[0;0],'W2',[1,1],'b2',0);
[sets,lo,hi] = exact_surrogate_star_reach(net,-1,2);
verifyEqual(testCase,numel(sets),2);
verifyEqual(testCase,lo,0,'AbsTol',1e-10);
verifyEqual(testCase,hi,2,'AbsTol',1e-10);
end

function teardownOnce(testCase)
path(testCase.TestData.previousPath);
end
