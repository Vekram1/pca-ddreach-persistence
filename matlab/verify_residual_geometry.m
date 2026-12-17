function report = verify_residual_geometry(folder)
%VERIFY_RESIDUAL_GEOMETRY Independently check PCA against every training chunk.
root = fileparts(fileparts(mfilename('fullpath')));
if nargin<1, folder = fullfile(root,'output','pca','hover_family_v2'); end
dataFolder = fullfile(root,'data','generated','hover_exp1_v1');
familyFolder = fullfile(root,'output','training','hover_family_v2');
config = jsondecode(fileread(fullfile(folder,'config.json')));
assert(strcmp(config.dataset_manifest_sha256,hover_file_sha256(fullfile(dataFolder,'manifest.json'))));
assert(strcmp(config.family_manifest_sha256,hover_file_sha256(fullfile(familyFolder,'manifest.json'))));
geometryManifest = jsondecode(fileread(fullfile(folder,'manifest.json')));
assert(strcmp(geometryManifest.status,'complete'));
assert(strcmp(geometryManifest.files.geometry_mat,hover_file_sha256(fullfile(folder,'geometry.mat'))));
g = load(fullfile(folder,'geometry.mat'));
family = jsondecode(fileread(fullfile(familyFolder,'manifest.json')));
data = jsondecode(fileread(fullfile(dataFolder,'manifest.json')));
models = cell(1,100);
for k=1:100
    filename = fullfile(familyFolder,family.segments(k).refit_file);
    assert(strcmp(family.segments(k).refit_sha256,hover_file_sha256(filename)));
    models{k} = load(filename);
end
assert(isequal(size(g.basis),[12,12,100]) && all(g.omega>0,'all'));
fixtureError = 0;
fixtureScores = zeros(size(g.check_errors,3),1);
for k=1:100
    V = g.basis(:,:,k);
    assert(max(abs(V'*V-eye(12)),[],'all')<1e-12);
    assert(max(abs(V'*g.covariance(:,:,k)*V-diag(g.eigenvalues(:,k))),[],'all')<1e-12);
    projected = V'*(squeeze(g.check_errors(:,k,:))-g.mean(:,k));
    fixtureError = max(fixtureError,max(abs(projected-squeeze(g.check_principal(:,k,:))),[],'all'));
    fixtureScores = max(fixtureScores,max(abs(projected)./g.omega(:,k),[],1)');
end
assert(fixtureError<1e-12 && max(abs(fixtureScores-g.check_scores))<1e-10);
sumErrors = zeros(12,100);
sumCenteredOuter = zeros(12,12,100);
maxPrincipal = zeros(12,100);
count = 0; chunks = 0; maxScore = 0;
started = tic;
for i=1:numel(data.chunks)
    entry = data.chunks(i);
    if ~strcmp(entry.split,'train'), continue; end
    filename = fullfile(dataFolder,entry.file);
    assert(strcmp(hover_file_sha256(filename),entry.file_sha256));
    loaded = load(filename,'samples');
    x = loaded.samples.initial_states;
    n = entry.num_trajectories;
    scores = zeros(1,n);
    for k=1:100
        model = models{k};
        predicted = model.W2*max(model.W1*x+model.b1(:),0)+model.b2(:);
        errors = reshape(loaded.samples.states(:,k+1,:),12,n)-predicted;
        centered = errors-g.mean(:,k);
        principal = g.basis(:,:,k)'*centered;
        sumErrors(:,k) = sumErrors(:,k)+sum(errors,2);
        sumCenteredOuter(:,:,k) = sumCenteredOuter(:,:,k)+centered*centered';
        maxPrincipal(:,k) = max(maxPrincipal(:,k),max(abs(principal),[],2));
        scores = max(scores,max(abs(principal)./g.omega(:,k),[],1));
    end
    count = count+n; chunks = chunks+1;
    maxScore = max(maxScore,max(scores));
    if mod(chunks,11)==0, fprintf('Independently checked %d training chunks.\n',chunks); end
end
assert(count==42000 && count==g.training_count && chunks==44);
meanError = max(abs(sumErrors/count-g.mean),[],'all');
covarianceError = max(abs(sumCenteredOuter/count-g.covariance),[],'all');
omegaError = max(abs(maxPrincipal-g.omega),[],'all');
assert(meanError<1e-12 && covarianceError<1e-12 && omegaError<1e-12 && maxScore<1+1e-9, ...
    'Independent MATLAB PCA statistics disagree with Python.');
report = struct('status','verified','training_count',count,'training_chunks',chunks, ...
    'segment_count',100,'principal_directions_per_segment',12,'calibration_accessed',false, ...
    'max_mean_difference',meanError,'max_covariance_difference',covarianceError, ...
    'max_omega_difference',omegaError,'max_fixture_projection_difference',fixtureError, ...
    'max_training_trajectory_score',maxScore,'runtime_seconds',toc(started), ...
    'matlab_version',version,'geometry_mat_sha256',hover_file_sha256(fullfile(folder,'geometry.mat')), ...
    'geometry_manifest_sha256',hover_file_sha256(fullfile(folder,'manifest.json')), ...
    'verification_script_sha256',hover_file_sha256(mfilename('fullpath')+".m"));
fid = fopen(fullfile(folder,'matlab_validation.json'),'w');
assert(fid>=0); closeFile = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(report,PrettyPrint=true));
fprintf('PCA geometry verified on all %d training trajectories: mean %.3g, covariance %.3g, omega %.3g.\n', ...
    count,meanError,covarianceError,omegaError);
end
