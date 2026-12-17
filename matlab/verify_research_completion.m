function verify_research_completion
%VERIFY_RESEARCH_COMPLETION Independently replay every fresh trajectory score.
root=fileparts(fileparts(mfilename('fullpath')));
protocolFile=fullfile(root,'configs','research_completion_v1.json');p=jsondecode(fileread(protocolFile));
folder=fullfile(root,p.output_folder);r=jsondecode(fileread(fullfile(folder,'results.json')));
assert(strcmp(r.protocol_sha256,hover_file_sha256(protocolFile)));
for name={'geometries.mat','scores.mat'}
    key=strrep(name{1},'.','_');
    assert(strcmp(r.files.(key),hover_file_sha256(fullfile(folder,name{1}))));
end
geometry=load(fullfile(folder,'geometries.mat'));expected=load(fullfile(folder,'scores.mat'));
family=fullfile(root,'output','training','hover_family_v2');fm=jsondecode(fileread(fullfile(family,'manifest.json')));
models=cell(1,100);
for q=1:100
    file=fullfile(family,fm.segments(q).refit_file);
    assert(strcmp(hover_file_sha256(file),fm.segments(q).refit_sha256));models{q}=load(file);
end
dataset=fullfile(root,p.dataset_folder);manifest=jsondecode(fileread(fullfile(dataset,'manifest.json')));
methods=p.methods;differences=zeros(1,numel(methods));count=0;started=tic;
for cohort=1:numel(p.cohorts)
    plan=p.cohorts(cohort);entries=manifest.cohorts.(plan.name).chunks;
    computed=zeros(plan.count,numel(methods));offset=0;
    for chunk=1:numel(entries)
        entry=entries(chunk);file=fullfile(dataset,entry.file);
        assert(strcmp(hover_file_sha256(file),entry.file_sha256));loaded=load(file,'samples');s=loaded.samples;
        x=s.initial_states;n=size(x,2);local=zeros(n,numel(methods));
        for q=1:100
            net=models{q};prediction=net.W2*max(net.W1*x+net.b1(:),0)+net.b2(:);
            error=reshape(s.states(:,q+1,:),12,n)-prediction;
            for k=1:numel(methods)
                method=methods{k};mean=geometry.([method,'_center']);basis=geometry.([method,'_basis']);scales=geometry.([method,'_scales']);
                z=(squeeze(basis(q,:,:))'*(error-mean(q,:)'))./scales(q,:)';
                if endsWith(method,'box'),score=max(abs(z),[],1);else,score=sqrt(sum(z.^2,1));end
                local(:,k)=max(local(:,k),score');
            end
        end
        computed(offset+(1:n),:)=local;offset=offset+n;
    end
    assert(offset==plan.count);count=count+offset;
    prefix=plan.name;
    for k=1:numel(methods)
        reference=expected.([prefix,'_',methods{k}]);
        differences(k)=max(differences(k),max(abs(computed(:,k)-reference(:))));
    end
    fprintf('Independently verified %s (%d trajectories).\n',plan.name,offset);
end
assert(max(differences)<1e-10);
validation=struct('status','verified','trajectory_count',count,'method_names',{methods}, ...
    'maximum_score_difference',differences,'runtime_seconds',toc(started), ...
    'protocol_sha256',hover_file_sha256(protocolFile),'results_sha256',hover_file_sha256(fullfile(folder,'results.json')), ...
    'source_sha256',hover_file_sha256(mfilename('fullpath')+".m"));
file=fullfile(folder,'matlab_validation.json');fid=fopen(file,'w');assert(fid>=0);
cleanup=onCleanup(@() fclose(fid));fprintf(fid,'%s\n',jsonencode(validation,PrettyPrint=true));
end
