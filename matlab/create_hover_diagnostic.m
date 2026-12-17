function create_hover_diagnostic
%CREATE_HOVER_DIAGNOSTIC Compare a fresh diagnostic batch with Figure 3.
% This batch is for simulator assessment, not final training or calibration.
root = fileparts(fileparts(mfilename('fullpath')));
dataDir = fullfile(root,'data','generated');
figureDir = fullfile(root,'output','figures');
if ~isfolder(dataDir), mkdir(dataDir); end
if ~isfolder(figureDir), mkdir(figureDir); end
started = tic;
samples = generate_hover_samples(1000,20261101);
elapsed = toc(started);
save(fullfile(dataDir,'hover_diagnostic_1000.mat'),'samples','-v7');

% Paper Figure 3's vertical limits, read visually from the published figure.
limits = [-3,3; -3,3; -0.5,2; -1.5,1.5; -2,2; -3,1; ...
    -0.15,0.15; -0.15,0.15; -0.15,0.15; -0.15,0.15; -0.15,0.15; -0.15,0.15];
f = figure('Visible','off','Color','w','Position',[100,100,1500,820]);
closeFigure = onCleanup(@() close(f));
tiledlayout(3,4,'TileSpacing','compact','Padding','compact');
meanState = mean(samples.states,3);
stdState = std(samples.states,0,3);
minState = min(samples.states,[],3);
maxState = max(samples.states,[],3);
for s = 1:12
    nexttile;
    cloud = squeeze(samples.states(s,:,:));
    plot(samples.time,cloud,'Color',[0.72,0.83,0.72],'LineWidth',0.3);
    hold on;
    plot(samples.time,meanState(s,:),'Color',[0.12,0.32,0.18],'LineWidth',1.5);
    title(sprintf('x_{%d}',s),'Color',[0.15,0.15,0.15]);
    xlabel('Time (seconds)'); xlim([0,5]); ylim(limits(s,:)); grid on;
    set(gca,'Color','w','XColor',[0.2,0.2,0.2],'YColor',[0.2,0.2,0.2], ...
        'GridColor',[0.6,0.6,0.6],'GridAlpha',0.2);
end
sgtitle({'1,000 diagnostic trajectories; Figure 3 state order and vertical scales', ...
    'Thin lines: simulations. Dark line: mean. Reachability bounds not computed.'}, ...
    'Color',[0.15,0.15,0.15]);
set(findall(f,'Type','text'),'Color',[0.15,0.15,0.15]);
exportgraphics(f,fullfile(figureDir,'hover_diagnostic_figure3_scales.png'), ...
    'Resolution',140,'BackgroundColor','white');

% Summaries of our data only: no paper curves have been digitized.
manifest = samples.metadata;
manifest.data_use = 'Simulator diagnostic only; keep outside final dataset splits';
manifest.generation_runtime_seconds = elapsed;
manifest.paper_vertical_limits = limits;
manifest.paper_curve_digitized = false;
manifest.comparison_type = 'Qualitative visual comparison; no numerical agreement established';
manifest.time = samples.time;
manifest.mean = meanState;
manifest.standard_deviation = stdState;
manifest.sample_min = minState;
manifest.sample_max = maxState;
fid = fopen(fullfile(dataDir,'hover_diagnostic_1000_manifest.json'),'w');
assert(fid >= 0,'Cannot open diagnostic manifest.');
closeFile = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(manifest,PrettyPrint=true));
fprintf('Diagnostic: %d trajectories generated in %.2f seconds.\n',1000,elapsed);
fprintf('Serial extrapolation for 42000: %.1f minutes (simulation only).\n', ...
    elapsed*42/60);
end
