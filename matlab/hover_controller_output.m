function output = hover_controller_output(controller, state)
%HOVER_CONTROLLER_OUTPUT Evaluate the recovered sigmoid controller in batches.
output = state;
for layer = 1:numel(controller.layers)
    output = 1./(1+exp(-(controller.weights{layer}*output+controller.biases{layer})));
end
output = controller.weights{end}*output+controller.biases{end};
end
