function report = compute_hover_surrogate_reachsets
%COMPUTE_HOVER_SURROGATE_REACHSETS LP-backed stars for all frozen final models.
% No trajectory files or calibration scores are read by this function.
root = fileparts(fileparts(mfilename('fullpath')));
familyFolder = fullfile(root,'output','training','hover_family_v2');
geometryFolder = fullfile(root,'output','pca','hover_family_v2');
dataFolder = fullfile(root,'data','generated','hover_exp1_v1');
nnvFolder = fullfile(root,'third_party','nnv');
out = fullfile(root,'output','reachability','hover_family_v2_training');
oldPath = path; restorePath = onCleanup(@() path(oldPath));
addpath(nnvFolder);
nnv = jsondecode(fileread(fullfile(nnvFolder,'manifest.json')));
for j=1:numel(nnv.files)
    f = nnv.files(j);
    assert(strcmp(hover_file_sha256(fullfile(nnvFolder,f.file)),f.sha256));
end
familyFile = fullfile(familyFolder,'manifest.json');
geometryFile = fullfile(geometryFolder,'manifest.json');
family = jsondecode(fileread(familyFile));
geometry = jsondecode(fileread(geometryFile));
assert(strcmp(family.status,'complete') && family.completed_segments==100);
assert(strcmp(geometry.status,'complete') && strcmp(geometry.family_manifest_sha256,hover_file_sha256(familyFile)));
assert(strcmp(geometry.dataset_manifest_sha256,hover_file_sha256(fullfile(dataFolder,'manifest.json'))));
assert(~family.calibration_accessed && ~geometry.calibration_accessed);
sourceHashes = struct('driver',hover_file_sha256(mfilename('fullpath')+".m"), ...
    'adapter',hover_file_sha256(fullfile(root,'matlab','surrogate_star_reach.m')));
inputLower = [-.2*ones(6,1);zeros(6,1)];
inputUpper = [.2*ones(6,1);zeros(6,1)];
if isfile(fullfile(out,'report.json'))
    report = jsondecode(fileread(fullfile(out,'report.json')));
    assert(strcmp(report.family_manifest_sha256,hover_file_sha256(familyFile)) && ...
        strcmp(report.geometry_manifest_sha256,hover_file_sha256(geometryFile)) && ...
        isequal(report.source_sha256,sourceHashes),'Reachability cache provenance differs.');
    assert(strcmp(report.bounds_sha256,hover_file_sha256(fullfile(out,'bounds.mat'))));
    assert(strcmp(report.stars_sha256,hover_file_sha256(fullfile(out,'surrogate_stars.mat'))));
    fprintf('Verified cached reachability for all 100 surrogate models.\n');
    return;
end
lower = zeros(12,101); upper = zeros(12,101);
lower(:,1) = inputLower; upper(:,1) = inputUpper;
stars = cell(1,100); entries = cell(1,100);
corners = [.4*(dec2bin(0:63,6)'-'0')-.2;zeros(6,64)];
inputStar = Star(inputLower,inputUpper);
started = tic;
for k=1:100
    record = family.segments(k);
    assert(record.step==k);
    filename = fullfile(familyFolder,record.refit_file);
    assert(strcmp(record.refit_sha256,hover_file_sha256(filename)));
    net = load(filename);
    timer = tic;
    [O,lo,hi] = surrogate_star_reach(net,inputLower,inputUpper);
    seconds = toc(timer);
    assert(isequal(size(lo),[12,1]) && all(isfinite([lo;hi])) && all(lo<=hi));
    x = [net.check_inputs',corners,zeros(12,1)];
    H = max(net.W1*x+net.b1(:),0);
    Y = net.W2*H+net.b2(:);
    % New ReLU predicates are unit generators at their corresponding neuron.
    % Recover their order from the hidden-star representation.
    hidden = LayerS(net.W1,net.b1(:),'poslin');
    S = hidden.reach(inputStar,'approx-star',[],0,[],'linprog');
    [rows,columns,values] = find(S.V(:,inputStar.nVar+2:end));
    assert(isequal(columns,(1:numel(columns))') && all(values==1));
    predicates = [x(1:6,:)/.2;H(rows,:)];
    reconstructionError = max(abs(O.V*[ones(1,size(x,2));predicates]-Y),[],'all');
    constraintViolation = max([0;reshape(O.C*predicates-O.d,[],1); ...
        reshape(O.predicate_lb-predicates,[],1);reshape(predicates-O.predicate_ub,[],1)]);
    boundViolation = max([0;reshape(lo-Y,[],1);reshape(Y-hi,[],1)]);
    assert(reconstructionError<1e-9 && constraintViolation<1e-9 && boundViolation<1e-9);
    lower(:,k+1) = lo; upper(:,k+1) = hi;
    stars{k} = O;
    entries{k} = struct('step',k,'refit_sha256',record.refit_sha256,'num_predicates',O.nVar, ...
        'runtime_seconds',seconds,'checked_inputs',size(x,2), ...
        'max_reconstruction_error',reconstructionError, ...
        'max_constraint_violation',constraintViolation,'max_bound_violation',boundViolation);
    if mod(k,20)==0, fprintf('Computed LP-backed reachability for %d/100 final models.\n',k); end
end
time = (0:100)*.05;
if ~isfolder(out), mkdir(out); end
save(fullfile(out,'bounds.mat'),'lower','upper','time','inputLower','inputUpper');
save(fullfile(out,'surrogate_stars.mat'),'stars','inputLower','inputUpper');
entries = [entries{:}];
report = struct('status','complete','method','approx-star','solver','linprog', ...
    'input_partition_count',1,'input_lower',inputLower,'input_upper',inputUpper, ...
    'model_count',100,'segments',entries,'calibration_accessed',false, ...
    'family_manifest_sha256',hover_file_sha256(familyFile), ...
    'geometry_manifest_sha256',hover_file_sha256(geometryFile), ...
    'nnv_manifest_sha256',hover_file_sha256(fullfile(nnvFolder,'manifest.json')), ...
    'nnv_revision',nnv.revision,'source_sha256',sourceHashes, ...
    'bounds_sha256',hover_file_sha256(fullfile(out,'bounds.mat')), ...
    'stars_sha256',hover_file_sha256(fullfile(out,'surrogate_stars.mat')), ...
    'runtime_seconds',toc(started),'matlab_version',version);
fid = fopen(fullfile(out,'report.json'),'w'); assert(fid>=0);
closeFile = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(report,PrettyPrint=true));
fprintf('Saved 100 surrogate star sets and LP projection bounds.\n');
end
