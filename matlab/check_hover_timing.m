function report = check_hover_timing
%CHECK_HOVER_TIMING Small paired sensitivity experiment, not a model fit.
root = fileparts(fileparts(mfilename('fullpath')));
oldPath = path;
restorePath = onCleanup(@() path(oldPath));
addpath(fullfile(root,'third_party','ddreach','hover'));
loaded = load(fullfile(root,'third_party','ddreach','hover','Control.mat'),'controller_nn');
stream = RandStream('mt19937ar','Seed',20261102);
count = 100;
initial = [0.4*rand(stream,6,count)-0.2; zeros(6,count)];
noise = randn(stream,12,100,count);
fine = zeros(12,101,count);
coarse = zeros(12,101,count);
for j = 1:count
    fine(:,:,j) = simulate(initial(:,j),noise(:,:,j),loaded.controller_nn,1);
    coarse(:,:,j) = simulate(initial(:,j),noise(:,:,j),loaded.controller_nn,2);
end
report = struct('seed',20261102,'num_trajectories',count, ...
    'comparison','0.05 vs 0.1 s held controller/noise; both recorded every 0.05 s', ...
    'initial_states_paired',true, ...
    'fine_final_mean',mean(fine(:,end,:),3), ...
    'coarse_final_mean',mean(coarse(:,end,:),3), ...
    'fine_final_standard_deviation',std(fine(:,end,:),0,3), ...
    'coarse_final_standard_deviation',std(coarse(:,end,:),0,3), ...
    'theoretical_final_yaw_rate_sd_fine',0.01*sqrt(5*0.05), ...
    'theoretical_final_yaw_rate_sd_coarse',0.01*sqrt(5*0.1), ...
    'frozen_update_seconds',0.05, ...
    'decision','Retain paper recording grid and update both controller and derivative noise at each record; preserve this as an explicit reconstruction assumption', ...
    'authors_exact_update_schedule_recovered',false);
folder = fullfile(root,'data','generated');
if ~isfolder(folder), mkdir(folder); end
fid = fopen(fullfile(folder,'hover_timing_sensitivity.json'),'w');
assert(fid>=0,'Cannot write timing report.');
closeFile = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(report,PrettyPrint=true));
fprintf('Timing check: theoretical final yaw-rate SD %.6f vs %.6f.\n', ...
    report.theoretical_final_yaw_rate_sd_fine,report.theoretical_final_yaw_rate_sd_coarse);
end

function states = simulate(initial,noise,controller,holdSteps)
dt = 0.05;
sigma = [0.05*ones(6,1);0.01*ones(6,1)];
options = odeset('RelTol',1e-6,'AbsTol',1e-9);
states = zeros(12,101);
states(:,1) = initial;
for k = 1:holdSteps:100
    control = NN(controller,initial);
    heldNoise = sigma.*noise(:,k);
    [~,values] = ode45(@(t,x) Quad_12(t,x,control,heldNoise), ...
        0:dt:holdSteps*dt,initial,options);
    states(:,k+1:k+holdSteps) = values(end-holdSteps+1:end,:)';
    initial = states(:,k+holdSteps);
end
assert(all(isfinite(states),'all'),'Timing diagnostic produced non-finite states.');
end
