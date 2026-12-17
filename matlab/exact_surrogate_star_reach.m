function [sets,lower,upper] = exact_surrogate_star_reach(net,inputLower,inputUpper)
%EXACT_SURROGATE_STAR_REACH Preserve every feasible ReLU activation region.
input = Star(inputLower(:),inputUpper(:));
layer = LayerS(net.W1,net.b1(:),'poslin');
hidden = layer.reach(input,'exact-star',[],0,[],'linprog');
sets = hidden;
lower = inf(size(net.W2,1),1); upper = -lower;
for j=1:numel(hidden)
    sets(j) = hidden(j).affineMap(net.W2,net.b2(:));
    [lo,hi] = sets(j).getRanges;
    lower = min(lower,lo); upper = max(upper,hi);
end
end
