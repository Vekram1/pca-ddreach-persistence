function report = finalize_ddreach_baseline
%FINALIZE_DDREACH_BASELINE Check all cached stars and combine their projections.
root=fileparts(fileparts(mfilename('fullpath')));
baseline=fullfile(root,'output','baseline','ddreach_author_checkpoint');
folder=fullfile(baseline,'reachability');
lower=inf(1200,1);upper=-lower;seconds=zeros(64,1);
source=hover_file_sha256(fullfile(root,'matlab','compute_ddreach_baseline_reach.m'));
config=jsondecode(fileread(fullfile(baseline,'config.json')));
records=cell(1,64);
for p=1:64
    metadata=fullfile(folder,sprintf('partition_%02d.json',p));
    file=fullfile(folder,sprintf('partition_%02d.mat',p));
    record=jsondecode(fileread(metadata));
    assert(record.partition==p && strcmp(record.model_sha256,config.model_sha256));
    assert(strcmp(record.source_sha256,source) && strcmp(record.file_sha256,hover_file_sha256(file)));
    loaded=load(file,'lower','upper','seconds');
    assert(all(isfinite([loaded.lower;loaded.upper])) && all(loaded.lower<=loaded.upper));
    lower=min(lower,loaded.lower);upper=max(upper,loaded.upper);seconds(p)=loaded.seconds;
    records{p}=record;
end
lower=[[-.2*ones(6,1);zeros(6,1)],reshape(lower,12,100)];
upper=[[.2*ones(6,1);zeros(6,1)],reshape(upper,12,100)];
time=(0:100)*.05;
save(fullfile(folder,'bounds.mat'),'lower','upper','time');
report=struct('status','complete','method','NNV approx-star','input_partition_count',64, ...
    'model_sha256',config.model_sha256,'source_sha256',source, ...
    'partition_runtime_seconds_sum',sum(seconds),'partition_runtime_seconds_mean',mean(seconds), ...
    'bounds_sha256',hover_file_sha256(fullfile(folder,'bounds.mat')),'partitions',[records{:}], ...
    'baseline_config_sha256',hover_file_sha256(fullfile(baseline,'config.json')));
fid=fopen(fullfile(folder,'report.json'),'w');assert(fid>=0);
cleanup=onCleanup(@()fclose(fid));fprintf(fid,'%s\n',jsonencode(report,PrettyPrint=true));
fprintf('Verified and combined all 64 baseline partitions.\n');
end
