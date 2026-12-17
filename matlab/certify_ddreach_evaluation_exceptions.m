function report = certify_ddreach_evaluation_exceptions
%CERTIFY_DDREACH_EVALUATION_EXCEPTIONS Check full-trajectory star-plus-box witnesses.
root=fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'third_party','nnv'));
evaluation=fullfile(root,'output','evaluation','hover_experiment1_v1');
baseline=fullfile(root,'output','baseline','ddreach_author_checkpoint');
targets=load(fullfile(evaluation,'exception_trajectories.mat'));
calibration=load(fullfile(baseline,'calibration.mat'));
indices=targets.baseline_failed_indices(:);
half=reshape(calibration.scales*calibration.radius,1200,1);
options=optimoptions('linprog','Display','none','ConstraintTolerance',1e-9,'OptimalityTolerance',1e-9);
certificates=cell(1,numel(indices));
for j=1:numel(indices)
    location=find(targets.indices==indices(j));
    y=reshape(targets.targets(:,:,location),1200,1);
    found=false; maxViolation=inf;
    for p=1:64
        file=fullfile(baseline,'reachability',sprintf('partition_%02d.mat',p));
        loaded=load(file,'fine');S=loaded.fine;
        G=S.V(:,2:end);c=S.V(:,1);
        A=[S.C;G;-G];b=[S.d;y+half-c;half-y+c];
        [alpha,~,exitflag]=linprog(zeros(S.nVar,1),A,b,[],[],S.predicate_lb,S.predicate_ub,options);
        if exitflag==1
            maxViolation=max([0;A*alpha-b;S.predicate_lb-alpha;alpha-S.predicate_ub]);
            if maxViolation<1e-7
                found=true;break;
            end
        end
    end
    if found
        save(fullfile(evaluation,sprintf('baseline_exception_%d_witness.mat',indices(j))), ...
            'alpha','p','y','maxViolation');
    end
    certificates{j}=struct('trajectory_index',indices(j),'included',found, ...
        'partition',p,'max_constraint_violation',maxViolation);
end
entries=[certificates{:}];
report=struct('status','complete','certificates',entries, ...
    'full_flowpipe_included',30000-sum(~[entries.included]), ...
    'scope','whole 1200-dimensional monolithic star plus calibrated axis error box', ...
    'source_sha256',hover_file_sha256(mfilename('fullpath')+".m"));
fid=fopen(fullfile(evaluation,'baseline_membership_certificates.json'),'w');assert(fid>=0);
cleanup=onCleanup(@()fclose(fid));fprintf(fid,'%s\n',jsonencode(report,PrettyPrint=true));
fprintf('Baseline additional joint-membership checks: %d/%d included.\n',sum([entries.included]),numel(indices));
end
