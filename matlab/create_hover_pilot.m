function create_hover_pilot
%CREATE_HOVER_PILOT Save 100 exploratory trajectories and their diagnostics.
root = fileparts(fileparts(mfilename('fullpath')));
dataDir = fullfile(root, 'data', 'generated');
figureDir = fullfile(root, 'output', 'figures');
if ~isfolder(dataDir), mkdir(dataDir); end
if ~isfolder(figureDir), mkdir(figureDir); end

started = tic;
samples = generate_hover_samples(100, 20261030);
elapsed = toc(started);
save(fullfile(dataDir, 'hover_pilot.mat'), 'samples', '-v7');
% Historical author format: one trajectory per column, including time zero.
Input_Data = samples.initial_states;
Output_Data = reshape(samples.states, [], 100);
save(fullfile(dataDir, 'hover_pilot_author_format.mat'), ...
    'Input_Data', 'Output_Data', '-v7');

manifest = samples.metadata;
manifest.generation_runtime_seconds = elapsed;
manifest.states_shape = size(samples.states);
manifest.time_zero_included = true;
manifest.state_min = squeeze(min(min(samples.states,[],2),[],3));
manifest.state_max = squeeze(max(max(samples.states,[],2),[],3));
manifest.data_use = 'Exploratory pilot only; not a training/calibration/test split';
fid = fopen(fullfile(dataDir, 'hover_pilot_manifest.json'), 'w');
assert(fid >= 0, 'Cannot open pilot manifest for writing.');
closeFile = onCleanup(@() fclose(fid));
fprintf(fid, '%s\n', jsonencode(manifest, PrettyPrint=true));

labels = {'Position x', 'Position y', 'Position z', ...
    'Body velocity u', 'Body velocity v', 'Body velocity w', ...
    'Roll', 'Pitch', 'Yaw', 'Angular rate p', 'Angular rate q', 'Angular rate r'};
f = figure('Visible','off','Color','w','Position',[100,100,1400,1000]);
closeFigure = onCleanup(@() close(f));
tiledlayout(4,3,'TileSpacing','compact','Padding','compact');
for s = 1:12
    nexttile;
    plot(samples.time, squeeze(samples.states(s,:,:)), 'Color',[0.65,0.75,0.83]);
    hold on;
    plot(samples.time, mean(squeeze(samples.states(s,:,:)),2), ...
        'Color',[0.12,0.27,0.38],'LineWidth',1.5);
    xlabel('Time (s)'); title(labels{s}); grid on;
end
sgtitle('Hovering quadcopter: 100 pilot simulations (thin lines); mean (dark)', ...
    'Color',[0.15,0.15,0.15]);
% Make exported colors independent of the user's MATLAB desktop theme.
set(findall(f,'Type','axes'),'Color','w','XColor',[0.2,0.2,0.2], ...
    'YColor',[0.2,0.2,0.2],'GridColor',[0.6,0.6,0.6],'GridAlpha',0.25);
set(findall(f,'Type','text'),'Color',[0.15,0.15,0.15]);
exportgraphics(f,fullfile(figureDir,'hover_pilot.png'), ...
    'Resolution',140,'BackgroundColor','white');

% Reopen the deliverable rather than validating only in-memory arrays.
reopened = load(fullfile(dataDir, 'hover_pilot.mat'), 'samples');
assert(isequaln(reopened.samples, samples), 'Saved dataset changed on reload.');
fprintf('Saved %d trajectories, %d states, %d time points in %.2f seconds.\n', ...
    size(samples.states,3),size(samples.states,1),size(samples.states,2),elapsed);
end
