function report = verify_ellipsoid_pilot
%VERIFY_ELLIPSOID_PILOT Recompute all 50,000 development scores independently.
root=fileparts(fileparts(mfilename('fullpath')));
out=fullfile(root,'output','extensions','ellipsoid_pilot_v1');
pca=fullfile(root,'output','pca','hover_family_v2');
family=fullfile(root,'output','training','hover_family_v2');
pilot=jsondecode(fileread(fullfile(out,'report.json')));
gm=jsondecode(fileread(fullfile(pca,'manifest.json')));
assert(strcmp(gm.files.geometry_mat,hover_file_sha256(fullfile(pca,'geometry.mat'))));
assert(strcmp(pilot.files.scores_mat,hover_file_sha256(fullfile(out,'scores.mat'))));
g=load(fullfile(pca,'geometry.mat'));
expected=load(fullfile(out,'scores.mat'));
fm=jsondecode(fileread(fullfile(family,'manifest.json')));
models=cell(1,100);
for q=1:100
    file=fullfile(family,fm.segments(q).refit_file);
    assert(strcmp(fm.segments(q).refit_sha256,hover_file_sha256(file)));
    models{q}=load(file);
end
folders={fullfile(root,'data','generated','hover_exp1_v1'), ...
    fullfile(root,'data','generated','hover_exp1_evaluation_v1')};
roles={'calibration','evaluation'};
referencesBox={expected.calibration_box,expected.development_box};
referencesEllipsoid={expected.calibration_ellipsoid,expected.development_ellipsoid};
maximumBoxDifference=0;maximumEllipsoidDifference=0;total=0;started=tic;
for split=1:2
    manifest=jsondecode(fileread(fullfile(folders{split},'manifest.json')));
    count=0;
    for j=1:numel(manifest.chunks)
        entry=manifest.chunks(j);
        if ~strcmp(entry.split,roles{split}),continue;end
        file=fullfile(folders{split},entry.file);
        assert(strcmp(entry.file_sha256,hover_file_sha256(file)));
        loaded=load(file,'samples');x=loaded.samples.initial_states;n=entry.num_trajectories;
        box=zeros(1,n);ellipsoid=zeros(1,n);
        for q=1:100
            net=models{q};
            predicted=net.W2*max(net.W1*x+net.b1(:),0)+net.b2(:);
            errors=reshape(loaded.samples.states(:,q+1,:),12,n)-predicted;
            normalized=(g.basis(:,:,q)'*(errors-g.mean(:,q)))./g.omega(:,q);
            box=max(box,max(abs(normalized),[],1));
            ellipsoid=max(ellipsoid,sqrt(sum(normalized.^2,1)));
        end
        ids=count+(1:n);
        maximumBoxDifference=max(maximumBoxDifference,max(abs(box'-referencesBox{split}(ids))));
        maximumEllipsoidDifference=max(maximumEllipsoidDifference,max(abs(ellipsoid'-referencesEllipsoid{split}(ids))));
        count=count+n;
    end
    assert(count==numel(referencesBox{split}));total=total+count;
    fprintf('Independently checked %d %s development trajectories.\n',count,roles{split});
end
thresholdDifference=abs(max(expected.calibration_ellipsoid)-pilot.ellipsoid_calibration.threshold);
assert(total==50000 && maximumBoxDifference<1e-10 && maximumEllipsoidDifference<1e-10 && thresholdDifference<1e-12);
report=struct('status','verified','stage','development_only','trajectory_count',total, ...
    'maximum_box_score_difference',maximumBoxDifference, ...
    'maximum_ellipsoid_score_difference',maximumEllipsoidDifference, ...
    'ellipsoid_threshold_difference',thresholdDifference,'runtime_seconds',toc(started), ...
    'pilot_report_sha256',hover_file_sha256(fullfile(out,'report.json')), ...
    'source_sha256',hover_file_sha256(mfilename('fullpath')+".m"));
fid=fopen(fullfile(out,'matlab_validation.json'),'w');assert(fid>=0);
cleanup=onCleanup(@()fclose(fid));fprintf(fid,'%s\n',jsonencode(report,PrettyPrint=true));
fprintf('Ellipsoid development scores verified on all 50,000 trajectories.\n');
end
