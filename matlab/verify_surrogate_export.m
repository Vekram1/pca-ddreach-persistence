function verify_surrogate_export(filename)
%VERIFY_SURROGATE_EXPORT Compare MATLAB predictions with saved PyTorch ones.
s = load(filename);
prediction = (s.W2*max(s.W1*s.check_inputs'+s.b1(:),0)+s.b2(:))';
maxError = max(abs(prediction-s.check_predictions),[],'all');
assert(maxError<1e-12,'MATLAB/PyTorch surrogate prediction mismatch.');
assert(all(s.alpha>0,'all') && s.q>=0);
report = struct('status','verified','max_absolute_prediction_difference',maxError, ...
    'num_checked_inputs',size(s.check_inputs,1),'step',s.step, ...
    'export_sha256',hover_file_sha256(filename),'matlab_version',version);
fid = fopen(fullfile(fileparts(filename),'matlab_export_validation.json'),'w');
assert(fid>=0,'Cannot write export report.');
closeFile = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(report,PrettyPrint=true));
fprintf('MATLAB export verified: max prediction difference %.3g across %d inputs.\n',maxError,size(prediction,1));
end
