function generate_persistence_inputs()
% Regenerate both cohorts from the two published seed lists.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'output','research_mismatch_v1'));
study = fullfile(root,'output','targeted_reachability_v1');
p = jsondecode(fileread(fullfile(study,'protocol.json')));
n = p.fit_count_per_regime + p.tune_count_per_regime + ...
    p.calibration_count_per_regime + p.test_count_per_regime;
for key = fieldnames(p.cases)'
    c = p.cases.(key{1});
    generate(study,key{1},n,c.seed,c.persistence,c.affected_axes_1_based);
end
c = p.probe;
generate(study,c.name,p.test_count_per_regime,c.seed, ...
    [repmat(c.force_persistence,3,1); repmat(c.torque_persistence,3,1)],[4:6 10:12]);
study = fullfile(root,'output','targeted_reachability_replay_v1');
p = jsondecode(fileread(fullfile(study,'protocol.json')));
for i = 1:numel(p.cases)
    c = p.cases(i);
    generate(study,c.name,p.count,c.seed,c.rho,c.axes);
end
    function generate(folder,name,count,seed,rho,axes)
        dest = fullfile(folder,'inputs',[name '.mat']);
        if isfile(dest), return; end
        if ~isfolder(fileparts(dest)), mkdir(fileparts(dest)); end
        if isempty(axes), rho = []; end
        simulate_persistent_hover(root,dest,count,seed,rho,axes);
    end
end
