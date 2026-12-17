function report = smoke_test_nnv_lp
%SMOKE_TEST_NNV_LP Verify installed linprog and pinned LP-backed NNV paths.
% Uses exported development networks only; no trajectories are loaded.
assert(~isempty(which('linprog')),'Optimization Toolbox linprog is not installed.');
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
options = optimoptions('linprog','Display','none','OptimalityTolerance',1e-10);
[solution,value,exitflag] = linprog([1;2],[-1,-1],-1,[],[],[0;0],[],options);
assert(exitflag==1 && abs(value-1)<1e-9 && norm(solution-[1;0],Inf)<1e-9, ...
    'Installed LP solver failed a known optimum.');
report = struct('nnv_revision',manifest.revision,'matlab_version',version, ...
    'optimization_toolbox',ver('optim'),'linprog_path',which('linprog'), ...
    'solver','linprog','optimality_tolerance',1e-10, ...
    'calibration_accessed',false,'lp_known_optimum',value);

% Mixed crossing/active/inactive ReLU network with exact range [5,12].
I = Star(-1,2);
hidden = LayerS([1;1;1],[0;3;-4],'poslin');
for method = {'approx-star','exact-star'}
    S = hidden.reach(I,method{1},[],0,[],'linprog');
    low = inf; high = -inf;
    for j=1:numel(S)
        O = S(j).affineMap([2,1,7],3);
        [lb,ub] = O.getRanges;
        low = min(low,lb); high = max(high,ub);
    end
    assert(abs(low-5)<1e-9 && abs(high-12)<1e-9, ...
        'LP-backed NNV analytic range mismatch.');
    report.(strrep(method{1},'-','_')) = struct('status','verified', ...
        'num_stars',numel(S),'lower',low,'upper',high);
end

inputLower = [-0.2*ones(6,1);zeros(6,1)];
inputUpper = [0.2*ones(6,1);zeros(6,1)];
I = Star(inputLower,inputUpper);
stream = RandStream('mt19937ar','Seed',20261102);
corners = 0.4*(dec2bin(0:63,6)'-'0')-0.2;
X = [[0.4*rand(stream,6,10000)-0.2;zeros(6,10000)], ...
    [corners;zeros(6,64)],zeros(12,1)];
steps = [1,50,100];
sets = cell(1,numel(steps)); entries = cell(1,numel(steps));
for i=1:numel(steps)
    step = steps(i);
    relative = fullfile('output','training',sprintf('segment_%03d_seed_20261102_q0.001',step),'surrogate.mat');
    filename = fullfile(root,relative);
    net = load(filename);
    hidden = LayerS(net.W1,net.b1(:),'poslin');
    started = tic;
    S = hidden.reach(I,'approx-star',[],0,[],'linprog');
    O = S.affineMap(net.W2,net.b2(:));
    propagationSeconds = toc(started);
    started = tic;
    [lb,ub] = O.getRanges;
    boundsSeconds = toc(started);
    assert(all(isfinite([lb;ub])) && all(lb<=ub),'Invalid LP-derived ranges.');
    relaxed = hidden.reach(I,'relax-star-range',[],1,[],'linprog');
    relaxed = relaxed.affineMap(net.W2,net.b2(:));
    [relaxedLower,relaxedUpper] = relaxed.estimateRanges;
    assert(all(lb>=relaxedLower-1e-9) && all(ub<=relaxedUpper+1e-9), ...
        'LP-derived bounds exceed conservative no-LP bounds.');
    H = max(net.W1*X+net.b1(:),0);
    [newRows,newCols,newValues] = find(S.V(:,I.nVar+2:end));
    assert(isequal(newCols,(1:numel(newCols))') && all(newValues==1), ...
        'Unexpected NNV ReLU predicate representation.');
    predicates = [X(1:6,:)/0.2;H(newRows,:)];
    Y = net.W2*H+net.b2(:);
    equalityError = max(abs(O.V*[ones(1,size(X,2));predicates]-Y),[],'all');
    constraintViolation = max([0;reshape(O.C*predicates-O.d,[],1); ...
        reshape(O.predicate_lb-predicates,[],1);reshape(predicates-O.predicate_ub,[],1)]);
    boundViolation = max([0;reshape(lb-Y,[],1);reshape(Y-ub,[],1)]);
    assert(equalityError<1e-9 && constraintViolation<1e-9 && boundViolation<1e-9, ...
        'Surrogate prediction violates LP-backed NNV bounds or star constraints.');
    entries{i} = struct('step',step,'time_seconds',step*0.05, ...
        'surrogate_file',relative,'surrogate_sha256',hover_file_sha256(filename), ...
        'lower',lb,'upper',ub,'relaxed_lower',relaxedLower,'relaxed_upper',relaxedUpper, ...
        'num_predicates',O.nVar,'propagation_seconds',propagationSeconds, ...
        'coordinate_bounds_seconds',boundsSeconds,'checked_inputs',size(X,2), ...
        'max_reconstruction_error',equalityError, ...
        'max_constraint_violation',constraintViolation,'max_bound_violation',boundViolation);
    sets{i} = O;
    fprintf('Step %d approx-star verified: propagation %.4g s, LP bounds %.4g s.\n', ...
        step,propagationSeconds,boundsSeconds);
end
report.input_lower = inputLower; report.input_upper = inputUpper;
report.random_seed = 20261102; report.random_inputs = 10000;
report.corner_inputs = 64; report.center_inputs = 1;
report.segments = [entries{:}];
report.status = 'lp_backed_nnv_smoke_test_passed';
report.script_sha256 = hover_file_sha256(mfilename('fullpath')+".m");
out = fullfile(root,'output','reachability','nnv_lp_smoke');
if ~exist(out,'dir'), mkdir(out); end
save(fullfile(out,'reachable_stars.mat'),'sets','inputLower','inputUpper','steps');
fid = fopen(fullfile(out,'report.json'),'w');
assert(fid>=0,'Cannot write LP-backed NNV report.');
closeFile = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(report,PrettyPrint=true));
fprintf('LP-backed NNV smoke test passed.\n');
end
