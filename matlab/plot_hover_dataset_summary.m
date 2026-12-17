function plot_hover_dataset_summary
%PLOT_HOVER_DATASET_SUMMARY Plot verified training statistics, not reachsets.
root = fileparts(fileparts(mfilename('fullpath')));
folder = fullfile(root,'data','generated','hover_exp1_v1');
report = jsondecode(fileread(fullfile(folder,'validation_report.json')));
assert(strcmp(report.status,'verified'));
t = report.time(:)';
limits = [-3,3;-3,3;-0.5,2;-1.5,1.5;-2,2;-3,1;repmat([-0.15,0.15],6,1)];
% Match the published figure's light greens and muted dashed outlines.
shadingColor = [184,220,184]/255;
meanColor = [102,153,102]/255;
extremaColor = [166,172,146]/255;
f = figure('Visible','off','Color','w','Position',[100,100,1500,820]);
closeFigure = onCleanup(@() close(f));
tiledlayout(3,4,'TileSpacing','compact','Padding','compact');
for s = 1:12
    nexttile;
    mu = report.training_mean(s,:);
    sd = report.training_standard_deviation(s,:);
    fill([t,fliplr(t)],[mu-2*sd,fliplr(mu+2*sd)],shadingColor, ...
        'EdgeColor','none');
    hold on;
    plot(t,report.training_min(s,:),'--','Color',extremaColor);
    plot(t,report.training_max(s,:),'--','Color',extremaColor);
    plot(t,mu,'Color',meanColor,'LineWidth',1.5);
    title(sprintf('x_{%d}',s),'Color',[0.15,0.15,0.15]);
    xlabel('Time (seconds)'); xlim([0,5]); ylim(limits(s,:)); grid on;
    set(gca,'Color','w','XColor',[0.2,0.2,0.2],'YColor',[0.2,0.2,0.2], ...
        'GridColor',[0.6,0.6,0.6],'GridAlpha',0.2);
end
sgtitle({'42,000 training trajectories: empirical summary', ...
    'Dark: mean; shading: mean +/- 2 SD; dashed: sample extrema. No reachability bounds.'}, ...
    'Color',[0.15,0.15,0.15]);
set(findall(f,'Type','text'),'Color',[0.15,0.15,0.15]);
out = fullfile(root,'output','figures');
if ~isfolder(out), mkdir(out); end
exportgraphics(f,fullfile(out,'hover_training_42000_summary.png'), ...
    'Resolution',140,'BackgroundColor','white');
end
