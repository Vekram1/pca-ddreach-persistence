function pilot_hover_exact_star(step)
%PILOT_HOVER_EXACT_STAR Measure the unmodified NNV exact-star region expansion.
root = fileparts(fileparts(mfilename('fullpath')));
out = fullfile(root,'output','reachability','exact_star_pilot');
if ~isfolder(out), mkdir(out); end
addpath(fullfile(root,'third_party','nnv'));
family = jsondecode(fileread(fullfile(root,'output','training','hover_family_v2','manifest.json')));
net = load(fullfile(root,'output','training','hover_family_v2',family.segments(step).refit_file));
input = Star([-.2*ones(6,1);zeros(6,1)],[.2*ones(6,1);zeros(6,1)]);
layer = LayerS(net.W1,net.b1(:),'poslin');
started = tic;
hidden = layer.reach(input,'exact-star',[],0,'display','linprog');
fprintf('\nExact hidden propagation completed: %d stars in %.3f seconds.\n',numel(hidden),toc(started));
save(fullfile(out,sprintf('step_%03d_hidden.mat',step)),'hidden','-v7.3');
end
