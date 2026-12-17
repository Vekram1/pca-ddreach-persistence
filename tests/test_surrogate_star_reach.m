function tests = test_surrogate_star_reach
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
testCase.TestData.oldPath = path;
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'matlab'),fullfile(root,'third_party','nnv'));
end

function teardownOnce(testCase)
path(testCase.TestData.oldPath);
end

function testUsesLPConstraintsToTightenOutputBounds(testCase)
% relu(x)+relu(-x)=abs(x), x in [-1,2]. Ignoring predicate constraints
% returns [0,3]; the LP-tightened approximate star has exact bounds [0,2].
w = struct('W1',[1;-1],'b1',[0;0],'W2',[1,1],'b2',0);
[~,lower,upper] = surrogate_star_reach(w,-1,2);
verifyEqual(testCase,lower,0,'AbsTol',1e-9);
verifyEqual(testCase,upper,2,'AbsTol',1e-9);
end

function testPreservesOutputOffsetWithActiveAndInactiveNeurons(testCase)
w = struct('W1',[1;1;1],'b1',[0;3;-4],'W2',[2,1,7],'b2',3);
[~,lower,upper] = surrogate_star_reach(w,-1,2);
verifyEqual(testCase,lower,5,'AbsTol',1e-9);
verifyEqual(testCase,upper,12,'AbsTol',1e-9);
end
