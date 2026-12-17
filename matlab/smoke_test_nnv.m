function report = smoke_test_nnv
%SMOKE_TEST_NNV Exercise pinned NNV with analytic and trained ReLU networks.
% Does not read trajectories or calibration data. Conservative bounds use
% relax-star-range with factor 1, then estimateRanges (no LP tightening).
root = fileparts(fileparts(mfilename('fullpath')));
oldPath = path;
restorePath = onCleanup(@() path(oldPath));
addpath(fullfile(root,'third_party','nnv'));
manifest = jsondecode(fileread(fullfile(root,'third_party','nnv','manifest.json')));
for i=1:numel(manifest.files)
    f = manifest.files(i);
    assert(strcmp(hover_file_sha256(fullfile(root,'third_party','nnv',f.file)),f.sha256), ...
        'NNV source checksum mismatch.');
end
report = struct('nnv_revision',manifest.revision,'matlab_version',version, ...
    'method','relax-star-range','relax_factor',1, ...
    'bound_method','estimateRanges','calibration_accessed',false, ...
    'linprog_available',~isempty(which('linprog')), ...
    'optimization_license',logical(license('test','Optimization_Toolbox')));

% Analytic network: 2*relu(x)+relu(x+3)+7*relu(x-4)+3, x in [-1,2].
% Its exact output range is [5,12]; includes crossing, active, inactive ReLUs.
I = Star(-1,2);
hidden = LayerS([1;1;1],[0;3;-4],'poslin');
S = hidden.reach(I,report.method,[],1,[],'linprog');
O = S.affineMap([2,1,7],3);
[lb,ub] = O.estimateRanges;
assert(abs(lb-5)<1e-12 && abs(ub-12)<1e-12,'Analytic NNV bound mismatch.');
report.analytic_range = [lb,ub];

% Attempt the actual LP-backed entry points, preserving failure diagnostics.
for method = {'approx-star','exact-star'}
    key = strrep(method{1},'-','_');
    try
        T = hidden.reach(I,method{1},[],0,[],'linprog');
        report.(key) = struct('status','ran','num_stars',numel(T));
    catch err
        report.(key) = struct('status','unavailable','identifier',err.identifier,'message',err.message);
    end
end

inputLower = [-0.2*ones(6,1);zeros(6,1)];
inputUpper = [0.2*ones(6,1);zeros(6,1)];
I = Star(inputLower,inputUpper);
stream = RandStream('mt19937ar','Seed',20261102);
X = [0.4*rand(stream,6,10000)-0.2;zeros(6,10000)];
corners = 0.4*(dec2bin(0:63,6)'-'0')-0.2;
X = [X,[corners;zeros(6,64)],zeros(12,1)];
report.input_lower = inputLower;
report.input_upper = inputUpper;
report.random_seed = 20261102;
report.random_inputs = 10000;
report.corner_inputs = 64;
steps = [1,50,100];
sets = cell(1,numel(steps));
entries = cell(1,numel(steps));
for i=1:numel(steps)
    step = steps(i);
    relative = fullfile('output','training',sprintf('segment_%03d_seed_20261102_q0.001',step),'surrogate.mat');
    filename = fullfile(root,relative);
    net = load(filename);
    started = tic;
    hidden = LayerS(net.W1,net.b1(:),'poslin');
    pre = I.affineMap(net.W1,net.b1(:));
    [preLower,preUpper] = pre.estimateRanges;
    ambiguous = find(preLower<0 & preUpper>0);
    S = hidden.reach(I,report.method,[],1,[],'linprog');
    O = S.affineMap(net.W2,net.b2(:));
    [lb,ub] = O.estimateRanges;
    elapsed = toc(started);
    assert(all(isfinite([lb;ub])) && all(lb<=ub),'Invalid reachability bounds.');
    % Actual input predicates, followed by one actual ReLU output per
    % ambiguous neuron, witness membership in the returned star constraints.
    H = max(net.W1*X+net.b1(:),0);
    % NNV orders new predicates by estimated range width. Recover the
    % corresponding neuron from its unit generator instead of assuming
    % ascending neuron order.
    [newRows,newCols,newValues] = find(S.V(:,I.nVar+2:end));
    assert(isequal(newCols,(1:numel(ambiguous))') && all(newValues==1), ...
        'Unexpected NNV ReLU predicate representation.');
    predicates = [X(1:6,:)/0.2;H(newRows,:)];
    Y = net.W2*H+net.b2(:);
    reconstructed = O.V*[ones(1,size(X,2));predicates];
    equalityError = max(abs(reconstructed-Y),[],'all');
    constraintViolation = max([0;reshape(O.C*predicates-O.d,[],1); ...
        reshape(O.predicate_lb-predicates,[],1);reshape(predicates-O.predicate_ub,[],1)]);
    boundViolation = max([0;reshape(lb-Y,[],1);reshape(Y-ub,[],1)]);
    assert(equalityError<1e-10 && constraintViolation<1e-10 && boundViolation<1e-10, ...
        'A surrogate prediction violates its NNV star representation.');
    entries{i} = struct('step',step,'time_seconds',step*0.05, ...
        'surrogate_file',relative,'surrogate_sha256',hover_file_sha256(filename), ...
        'lower',lb,'upper',ub,'num_predicates',O.nVar, ...
        'ambiguous_neurons',numel(ambiguous),'runtime_seconds',elapsed, ...
        'checked_inputs',size(X,2),'max_reconstruction_error',equalityError, ...
        'max_constraint_violation',constraintViolation,'max_bound_violation',boundViolation);
    sets{i} = O;
    fprintf('Step %d NNV star: %d predicates, %d checked inputs, %.4g s.\n', ...
        step,O.nVar,size(X,2),elapsed);
end
report.segments = [entries{:}];
report.status = 'relaxed_star_smoke_test_passed';
report.script_sha256 = hover_file_sha256(mfilename('fullpath')+".m");
out = fullfile(root,'output','reachability','nnv_smoke');
if ~exist(out,'dir'), mkdir(out); end
save(fullfile(out,'reachable_stars.mat'),'sets','inputLower','inputUpper','steps');
fid = fopen(fullfile(out,'report.json'),'w');
assert(fid>=0,'Cannot write NNV report.');
closeFile = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(report,PrettyPrint=true));
fprintf('NNV relaxed-star smoke test passed. LP-backed methods: %s / %s.\n', ...
    report.approx_star.status,report.exact_star.status);
end
