function report = verify_hover_calibration(folder)
%VERIFY_HOVER_CALIBRATION Recompute every reserved score independently in MATLAB.
root = fileparts(fileparts(mfilename('fullpath')));
if nargin<1
    folder = fullfile(root,'output','calibration','hover_family_v2_delta_0.9999_tau_0');
end
dataFolder = fullfile(root,'data','generated','hover_exp1_v1');
familyFolder = fullfile(root,'output','training','hover_family_v2');
pcaFolder = fullfile(root,'output','pca','hover_family_v2');
result = jsondecode(fileread(fullfile(folder,'report.json')));
config = jsondecode(fileread(fullfile(folder,'config.json')));
assert(strcmp(result.status,'complete'));
assert(strcmp(result.dataset_manifest_sha256,hover_file_sha256(fullfile(dataFolder,'manifest.json'))));
assert(strcmp(result.family_manifest_sha256,hover_file_sha256(fullfile(familyFolder,'manifest.json'))));
assert(strcmp(result.geometry_manifest_sha256,hover_file_sha256(fullfile(pcaFolder,'manifest.json'))));
gm = jsondecode(fileread(fullfile(pcaFolder,'manifest.json')));
assert(strcmp(gm.files.geometry_mat,hover_file_sha256(fullfile(pcaFolder,'geometry.mat'))));
assert(strcmp(result.files.scores_mat,hover_file_sha256(fullfile(folder,'scores.mat'))));
g = load(fullfile(pcaFolder,'geometry.mat'));
expected = load(fullfile(folder,'scores.mat'));
family = jsondecode(fileread(fullfile(familyFolder,'manifest.json')));
data = jsondecode(fileread(fullfile(dataFolder,'manifest.json')));
assert(all(g.omega>0,'all'));
models = cell(1,100);
for k=1:100
    path = fullfile(familyFolder,family.segments(k).refit_file);
    assert(strcmp(family.segments(k).refit_sha256,hover_file_sha256(path)));
    models{k} = load(path);
end
scores = zeros(data.calibration_count,1);
count = 0; chunks = 0;
started = tic;
for i=1:numel(data.chunks)
    entry = data.chunks(i);
    if ~strcmp(entry.split,'calibration'), continue; end
    path = fullfile(dataFolder,entry.file);
    assert(strcmp(entry.file_sha256,hover_file_sha256(path)));
    loaded = load(path,'samples');
    x = loaded.samples.initial_states;
    n = entry.num_trajectories;
    local = zeros(1,n);
    for k=1:100
        net = models{k};
        predicted = net.W2*max(net.W1*x+net.b1(:),0)+net.b2(:);
        errors = reshape(loaded.samples.states(:,k+1,:),12,n)-predicted;
        principal = g.basis(:,:,k)'*(errors-g.mean(:,k));
        local = max(local,max(abs(principal)./g.omega(:,k),[],1));
    end
    scores(count+(1:n)) = local';
    count = count+n; chunks = chunks+1;
end
assert(count==20000 && chunks==20 && count==result.calibration_count);
scoreError = max(abs(scores-expected.pca_scores));
rank = ceil((count+1)*(1+1/count)*(str2double(config.coverage)+str2double(config.shift)));
sorted = sort(scores);
assert(rank==20000 && rank==result.pca.rank);
thresholdError = abs(sorted(rank)-result.pca.threshold);
assert(scoreError<1e-10 && thresholdError<1e-10);
report = struct('status','verified','calibration_count',count,'calibration_chunks',chunks, ...
    'training_accessed',false,'models_refitted',false,'geometry_refitted',false, ...
    'pca_max_score_difference',scoreError,'pca_threshold_difference',thresholdError, ...
    'pca_threshold',sorted(rank),'rank',rank,'axis_scores_independently_verified',false, ...
    'runtime_seconds',toc(started),'matlab_version',version, ...
    'calibration_report_sha256',hover_file_sha256(fullfile(folder,'report.json')), ...
    'verification_source_sha256',hover_file_sha256(mfilename('fullpath')+".m"));
fid = fopen(fullfile(folder,'matlab_validation.json'),'w');
assert(fid>=0); closeFile = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(report,PrettyPrint=true));
fprintf('Verified all %d PCA calibration scores: maximum difference %.3g; threshold %.12g.\n', ...
    count,scoreError,sorted(rank));
end
