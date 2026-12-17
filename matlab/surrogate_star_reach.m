function [reachable,lower,upper] = surrogate_star_reach(weights,inputLower,inputUpper)
%SURROGATE_STAR_REACH Propagate a two-affine-layer ReLU export through NNV.
input = Star(inputLower(:),inputUpper(:));
hidden = LayerS(weights.W1,weights.b1(:),'poslin');
hiddenReach = hidden.reach(input,'approx-star',[],0,[],'linprog');
reachable = hiddenReach.affineMap(weights.W2,weights.b2(:));
[lower,upper] = reachable.getRanges;
end
