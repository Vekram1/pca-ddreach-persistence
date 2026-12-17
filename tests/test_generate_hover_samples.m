function tests = test_generate_hover_samples
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
root = fileparts(fileparts(mfilename('fullpath')));
testCase.TestData.previousPath = path;
addpath(fullfile(root, 'matlab'));
addpath(fullfile(root, 'third_party', 'ddreach', 'hover'));
testCase.TestData.root = root;
end

function testSameSeedReproducesWithoutChangingGlobalRandomStream(testCase)
before = rng;
first = generate_hover_samples(1, 17);
second = generate_hover_samples(1, 17);
third = generate_hover_samples(1, 18);
verifyEqual(testCase, first.states, second.states);
verifyEqual(testCase, first.derivative_noise, second.derivative_noise);
verifyNotEqual(testCase, first.initial_states, third.initial_states);
verifyNotEqual(testCase, first.derivative_noise, third.derivative_noise);
verifyEqual(testCase, rng, before);
end

function testMatControllerMatchesRecoveredTextController(testCase)
vendor = fullfile(testCase.TestData.root, 'third_party', 'ddreach', 'hover');
loaded = load(fullfile(vendor, 'Control.mat'), 'controller_nn');
parsed = NN_Reader_for_Quad(fullfile(vendor, 'quad_controller_3_64'));
verifyEqual(testCase, parsed.weights, loaded.controller_nn.weights, 'AbsTol', 1e-12);
verifyEqual(testCase, parsed.biases, loaded.controller_nn.biases, 'AbsTol', 1e-12);
verifyEqual(testCase, parsed.layers, loaded.controller_nn.layers);
inputs = [zeros(12,1), linspace(-0.2,0.2,12)'];
for j = 1:size(inputs,2)
    verifyEqual(testCase, NN(parsed,inputs(:,j)), ...
        NN(loaded.controller_nn,inputs(:,j)), 'AbsTol', 1e-12);
end
end

function testFastControllerMatchesAuthorImplementation(testCase)
vendor = fullfile(testCase.TestData.root, 'third_party', 'ddreach', 'hover');
loaded = load(fullfile(vendor,'Control.mat'),'controller_nn');
stream = RandStream('mt19937ar','Seed',321);
inputs = [zeros(12,1), randn(stream,12,20)];
actual = hover_controller_output(loaded.controller_nn,inputs);
expected = zeros(3,size(inputs,2));
for j = 1:size(inputs,2)
    expected(:,j) = NN(loaded.controller_nn,inputs(:,j));
end
verifyEqual(testCase,actual,expected,'AbsTol',1e-12);
end

function testLoggedControlAndNoiseReplayStateTransition(testCase)
samples = generate_hover_samples(1, 12);
% Independently replay an interior interval from the saved inputs.
k = 43;
options = odeset('RelTol',samples.metadata.relative_tolerance, ...
    'AbsTol',samples.metadata.absolute_tolerance);
[~, expected] = ode45(@(t,x) Quad_12(t,x,samples.controls(:,k,1), ...
    samples.derivative_noise(:,k,1)), [0,0.05], samples.states(:,k,1), options);
verifyEqual(testCase, samples.states(:,k+1,1), expected(end,:)', 'AbsTol', 1e-12);
end

function testZeroNoiseAndHoverTrimPhysics(testCase)
samples = generate_hover_samples(1, 2, 0);
verifyEqual(testCase, samples.derivative_noise, zeros(12,100));
verifyEqual(testCase, Quad_12(0,zeros(12,1),zeros(3,1),zeros(12,1)), zeros(12,1));
end

function teardownOnce(testCase)
path(testCase.TestData.previousPath);
end

function testBatchIncludesInitialStateAndFiveSecondTrajectory(testCase)
samples = generate_hover_samples(2, 123);
assert(isstruct(samples), 'Generator must return a dataset with named fields.');
verifySize(testCase, samples.states, [12, 101, 2]);
verifySize(testCase, samples.initial_states, [12, 2]);
verifyEqual(testCase, samples.time, (0:100)*0.05, 'AbsTol', 1e-12);
verifyEqual(testCase, reshape(samples.states(:,1,:),12,[]), samples.initial_states);
verifyTrue(testCase, all(isfinite(samples.states), 'all'));
verifyLessThanOrEqual(testCase, abs(samples.initial_states(1:6,:)), 0.2*ones(6,2));
verifyEqual(testCase, samples.initial_states(7:12,:), zeros(6,2));
end
