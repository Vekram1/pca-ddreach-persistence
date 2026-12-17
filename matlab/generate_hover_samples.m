function samples = generate_hover_samples(numTrajectories, seed, noiseScale)
%GENERATE_HOVER_SAMPLES Generate a reproducible hovering-quad pilot batch.
arguments
    numTrajectories (1,1) double {mustBeInteger,mustBePositive}
    seed (1,1) double {mustBeInteger,mustBeNonnegative}
    noiseScale (1,1) double {mustBeNonnegative,mustBeFinite} = 1
end
root = fileparts(fileparts(mfilename('fullpath')));
vendor = fullfile(root, 'third_party', 'ddreach', 'hover');
previousPath = path;
restorePath = onCleanup(@() path(previousPath));
addpath(vendor);
loaded = load(fullfile(vendor, 'Control.mat'), 'controller_nn');
controller = loaded.controller_nn;

dt = 0.05;
horizon = 100;
noiseStd = noiseScale * [0.05*ones(6,1); 0.01*ones(6,1)];
stream = RandStream('mt19937ar', 'Seed', seed);
options = odeset('RelTol', 1e-6, 'AbsTol', 1e-9);
states = zeros(12, horizon+1, numTrajectories);
initialStates = zeros(12, numTrajectories);
derivativeNoise = zeros(12, horizon, numTrajectories);
controls = zeros(3, horizon, numTrajectories);

for j = 1:numTrajectories
    initial = [0.4*rand(stream,6,1)-0.2; zeros(6,1)];
    initialStates(:,j) = initial;
    states(:,1,j) = initial;
    for k = 1:horizon
        control = hover_controller_output(controller, initial);
        noise = noiseStd .* randn(stream,12,1);
        [~, solution] = ode45(@(t,x) Quad_12(t,x,control,noise), ...
            [0,dt], initial, options);
        initial = solution(end,:)';
        assert(all(isfinite(initial)), 'Non-finite state in trajectory %d, step %d.', j,k);
        states(:,k+1,j) = initial;
        derivativeNoise(:,k,j) = noise;
        controls(:,k,j) = control;
    end
end

samples.initial_states = initialStates;
samples.states = states;
samples.time = (0:horizon)*dt;
samples.derivative_noise = derivativeNoise;
samples.controls = controls;
samples.metadata = struct( ...
    'status', 'pilot_not_validated_paper_dataset', ...
    'seed', seed, 'rng', 'mt19937ar', ...
    'num_trajectories', numTrajectories, ...
    'time_step_seconds', dt, 'horizon_steps', horizon, ...
    'initial_distribution', 'Uniform first six coordinates [-0.2,0.2]; remaining zero', ...
    'noise_std', noiseStd, ...
    'noise_convention', 'Gaussian derivative noise sampled and held each 0.05 s', ...
    'controller_update_seconds', dt, ...
    'measurement_noise', 'none', ...
    'solver', 'ode45', 'relative_tolerance', 1e-6, 'absolute_tolerance', 1e-9, ...
    'state_order', 'position[1:3],body_velocity[4:6],Euler_angles[7:9],angular_rates[10:12]', ...
    'upstream_repository', 'Navidhashemicodes/DDReach', ...
    'upstream_commit', 'ad22edbfda50774355af2b46503791709478dce1', ...
    'controller_git_blob', 'c0741658e2f0bbb95e61d1bc6fcb2d0f086adc56', ...
    'matlab_version', version);
end
