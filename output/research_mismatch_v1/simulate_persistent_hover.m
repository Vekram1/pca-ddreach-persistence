function simulate_persistent_hover(root, destination, count, seed, persistence, axes)
% Keep the hover model, controller cadence, and stationary noise variance fixed.
vendor = fullfile(root, 'third_party', 'ddreach', 'hover');
addpath(vendor, fullfile(root, 'matlab'));
loaded = load(fullfile(vendor, 'Control.mat'), 'controller_nn');
controller = loaded.controller_nn;
stream = RandStream('mt19937ar', 'Seed', seed);
options = odeset('RelTol', 1e-6, 'AbsTol', 1e-9);
dt = 0.05;
horizon = 100;
sigma = [0.05*ones(6,1); 0.01*ones(6,1)];
rho = zeros(12, 1);
rho(axes) = persistence;
innovation = sigma .* sqrt(1-rho.^2);
states = zeros(12, horizon+1, count);
initialStates = zeros(12, count);
disturbance = zeros(12, horizon, count);
for j = 1:count
    state = [0.4*rand(stream,6,1)-0.2; zeros(6,1)];
    noise = zeros(12, 1);
    initialStates(:,j) = state;
    states(:,1,j) = state;
    for k = 1:horizon
        control = hover_controller_output(controller, state);
        if k == 1
            noise = sigma .* randn(stream, 12, 1);
        else
            noise = rho .* noise + innovation .* randn(stream, 12, 1);
        end
        [~, solution] = ode45(@(t,x) Quad_12(t,x,control,noise), [0,dt], state, options);
        state = solution(end,:)';
        assert(all(isfinite(state)), 'Invalid simulated state');
        states(:,k+1,j) = state;
        disturbance(:,k,j) = noise;
    end
end
samples = struct('initial_states', initialStates, 'states', states, ...
    'time', (0:horizon)*dt, 'derivative_noise', disturbance, ...
    'metadata', struct('seed', seed, 'rho', rho, 'noise_std', sigma));
save(destination, 'samples', '-v7');
end
