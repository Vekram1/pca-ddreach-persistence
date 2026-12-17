function compute_ddreach_baseline_reach(partitions)
%COMPUTE_DDREACH_BASELINE_REACH NNV approximate stars on the author's 64 boxes.
if nargin<1, partitions=1:64; end
root = fileparts(fileparts(mfilename('fullpath')));
oldPath = path; restore = onCleanup(@() path(oldPath));
addpath(fullfile(root,'third_party','nnv'));
author = fullfile(root,'output','reference','baseline_audit');
baseline = fullfile(root,'output','baseline','ddreach_author_checkpoint');
out = fullfile(baseline,'reachability');
if ~isfolder(out), mkdir(out); end
config = jsondecode(fileread(fullfile(baseline,'config.json')));
modelFile = fullfile(author,'Main_network_Quad_stochasticsystem.mat');
assert(strcmp(config.model_sha256,hover_file_sha256(modelFile)));
loaded = load(modelFile,'net'); net = loaded.net;
calibration = load(fullfile(baseline,'calibration.mat'));
T = sparse(1200,600);
for q=1:100
    rows=(q-1)*12+(1:12);
    if mod(q,2)==0
        columns=(q/2-1)*12+(1:12); T(rows,columns)=eye(12);
    else
        k=(q+1)/2;
        T(rows,(k-1)*12+(1:12))=.5*eye(12);
        if k>1, T(rows,(k-2)*12+(1:12))=.5*eye(12); end
    end
end
% Check interpolation and MATLAB/Python checkpoint conventions before reachability.
x=calibration.check_inputs;
h=max(net.weights{1}*x+net.biases{1}(:),0);
h=max(net.weights{2}*h+net.biases{2}(:),0);
predicted=T*(net.weights{3}*h+net.biases{3}(:));
predicted(1:12,:)=predicted(1:12,:)+.5*x;
assert(max(abs(predicted-calibration.check_predictions),[],'all')<1e-10);
for p=partitions
    output=fullfile(out,sprintf('partition_%02d.mat',p));
    metadata=fullfile(out,sprintf('partition_%02d.json',p));
    if isfile(metadata)
        saved=jsondecode(fileread(metadata));
        assert(strcmp(saved.file_sha256,hover_file_sha256(output)));
        assert(strcmp(saved.model_sha256,config.model_sha256));
        continue;
    end
    bits=dec2bin(p-1,6)'-'0';
    lo=[-.2+.2*bits;zeros(6,1)]; hi=lo+[.2*ones(6,1);zeros(6,1)];
    input=Star(lo,hi);
    timer=tic;
    layer1=LayerS(net.weights{1},net.biases{1}(:),'poslin');
    a=layer1.reach(input,'approx-star',[],0,[],'linprog');
    layer2=LayerS(net.weights{2},net.biases{2}(:),'poslin');
    a=layer2.reach(a,'approx-star',[],0,[],'linprog');
    coarse=a.affineMap(net.weights{3},net.biases{3}(:));
    fine=coarse.affineMap(T,zeros(1200,1));
    fine.V(1:12,1:input.nVar+1)=fine.V(1:12,1:input.nVar+1)+.5*input.V;
    [lower,upper]=fine.getRanges;
    seconds=toc(timer);
    assert(all(isfinite([lower;upper])) && all(lower<=upper));
    save(output,'fine','lower','upper','lo','hi','seconds','-v7.3');
    record=struct('partition',p,'model_sha256',config.model_sha256, ...
        'source_sha256',hover_file_sha256(mfilename('fullpath')+".m"), ...
        'file_sha256',hover_file_sha256(output),'runtime_seconds',seconds,'num_predicates',fine.nVar);
    fid=fopen(metadata,'w'); assert(fid>=0);
    fprintf(fid,'%s\n',jsonencode(record,PrettyPrint=true)); fclose(fid);
    fprintf('Baseline partition %d/64 finished in %.3f seconds.\n',p,seconds);
end
end
