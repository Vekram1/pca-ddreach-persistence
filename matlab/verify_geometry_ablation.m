function report = verify_geometry_ablation
%VERIFY_GEOMETRY_ABLATION Independent training-scale and four-score calculations.
root=fileparts(fileparts(mfilename('fullpath')));
out=fullfile(root,'output','extensions','geometry_ablation_v1');
family=fullfile(root,'output','training','hover_family_v2');
data=fullfile(root,'data','generated','hover_exp1_v1');
development=fullfile(root,'data','generated','hover_exp1_evaluation_v1');
result=jsondecode(fileread(fullfile(out,'report.json')));
assert(strcmp(result.files.geometry_mat,hover_file_sha256(fullfile(out,'geometry.mat'))));
assert(strcmp(result.files.scores_mat,hover_file_sha256(fullfile(out,'scores.mat'))));
g=load(fullfile(out,'geometry.mat'));expected=load(fullfile(out,'scores.mat'));
fm=jsondecode(fileread(fullfile(family,'manifest.json')));models=cell(1,100);
for q=1:100
    file=fullfile(family,fm.segments(q).refit_file);
    assert(strcmp(fm.segments(q).refit_sha256,hover_file_sha256(file)));
    models{q}=load(file);
end
manifest=jsondecode(fileread(fullfile(data,'manifest.json')));
axisScales=zeros(12,100);trainingCount=0;started=tic;
for j=1:numel(manifest.chunks)
    entry=manifest.chunks(j);if ~strcmp(entry.split,'train'),continue;end
    file=fullfile(data,entry.file);assert(strcmp(entry.file_sha256,hover_file_sha256(file)));
    loaded=load(file,'samples');x=loaded.samples.initial_states;n=entry.num_trajectories;
    for q=1:100
        net=models{q};predicted=net.W2*max(net.W1*x+net.b1(:),0)+net.b2(:);
        centered=reshape(loaded.samples.states(:,q+1,:),12,n)-predicted-g.mean(:,q);
        axisScales(:,q)=max(axisScales(:,q),max(abs(centered),[],2));
    end
    trainingCount=trainingCount+n;
end
scaleError=max(abs(axisScales-g.axis_scales),[],'all');assert(trainingCount==42000 && scaleError<1e-12);
folders={data,development};roles={'calibration','evaluation'};prefixes={'calibration_','development_'};
names={'axis_box','axis_ellipsoid','pca_box','pca_ellipsoid'};
errors=zeros(1,4);counts=zeros(1,2);
for split=1:2
    manifest=jsondecode(fileread(fullfile(folders{split},'manifest.json')));cursor=0;
    for j=1:numel(manifest.chunks)
        entry=manifest.chunks(j);if ~strcmp(entry.split,roles{split}),continue;end
        file=fullfile(folders{split},entry.file);assert(strcmp(entry.file_sha256,hover_file_sha256(file)));
        loaded=load(file,'samples');x=loaded.samples.initial_states;n=entry.num_trajectories;
        scores=zeros(4,n);
        for q=1:100
            net=models{q};predicted=net.W2*max(net.W1*x+net.b1(:),0)+net.b2(:);
            centered=reshape(loaded.samples.states(:,q+1,:),12,n)-predicted-g.mean(:,q);
            a=centered./g.axis_scales(:,q);p=(g.pca_basis(:,:,q)'*centered)./g.pca_scales(:,q);
            scores=max(scores,[max(abs(a),[],1);sqrt(sum(a.^2,1));max(abs(p),[],1);sqrt(sum(p.^2,1))]);
        end
        for k=1:4
            reference=expected.([prefixes{split},names{k}]);
            errors(k)=max(errors(k),max(abs(scores(k,:)'-reference(cursor+(1:n)))));
        end
        cursor=cursor+n;
    end
    counts(split)=cursor;
    fprintf('Independently checked four scores on %d %s development trajectories.\n',cursor,roles{split});
end
assert(isequal(counts,[20000,30000]) && all(errors<1e-10));
report=struct('status','verified','stage','development_only','training_count',trainingCount, ...
    'development_calibration_count',counts(1),'development_evaluation_count',counts(2), ...
    'max_axis_scale_difference',scaleError,'variant_names',{names},'max_score_difference_by_variant',errors, ...
    'runtime_seconds',toc(started),'ablation_report_sha256',hover_file_sha256(fullfile(out,'report.json')), ...
    'source_sha256',hover_file_sha256(mfilename('fullpath')+".m"));
fid=fopen(fullfile(out,'matlab_validation.json'),'w');assert(fid>=0);cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s\n',jsonencode(report,PrettyPrint=true));
fprintf('Verified all training scales and four variants across 92,000 trajectories.\n');
end
