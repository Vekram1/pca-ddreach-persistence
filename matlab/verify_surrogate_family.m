function report = verify_surrogate_family(folder)
%VERIFY_SURROGATE_FAMILY Verify all final exports against PyTorch fixtures.
root = fileparts(fileparts(mfilename('fullpath')));
if nargin<1
    folder = fullfile(root,'output','training','hover_family_v2');
end
manifestFile = fullfile(folder,'manifest.json');
family = jsondecode(fileread(manifestFile));
assert(strcmp(family.status,'complete') && family.completed_segments==100, ...
    'The surrogate family is incomplete.');
assert(~family.calibration_accessed && family.training_samples==42000, ...
    'Unexpected training data provenance.');
assert(isequal([family.segments.step],1:100),'Expected exactly steps 1 through 100.');
entries = cell(1,100);
for i=1:100
    segment = family.segments(i);
    filename = fullfile(folder,segment.refit_file);
    assert(strcmp(hover_file_sha256(filename),segment.refit_sha256), ...
        'Family export checksum mismatch.');
    s = load(filename);
    assert(s.step==i && s.training_samples==42000 && s.epochs==segment.selected_epoch);
    assert(isequal(size(s.W1),[24,12]) && isequal(size(s.W2),[12,24]));
    assert(all(isfinite([s.W1(:);s.W2(:);s.b1(:);s.b2(:);s.alpha(:);s.q])));
    assert(all(s.alpha>0,'all') && s.q>=0);
    prediction = (s.W2*max(s.W1*s.check_inputs'+s.b1(:),0)+s.b2(:))';
    maxError = max(abs(prediction-s.check_predictions),[],'all');
    assert(maxError<1e-12,'MATLAB/PyTorch family prediction mismatch.');
    entries{i} = struct('step',i,'checked_inputs',size(s.check_inputs,1), ...
        'max_absolute_prediction_difference',maxError,'export_sha256',segment.refit_sha256);
end
entries = [entries{:}];
report = struct('status','verified','segments',entries,'num_segments',100, ...
    'num_predictions',sum([entries.checked_inputs]), ...
    'max_absolute_prediction_difference',max([entries.max_absolute_prediction_difference]), ...
    'training_samples_per_model',42000,'calibration_accessed',false, ...
    'family_manifest_sha256',hover_file_sha256(manifestFile),'matlab_version',version, ...
    'verification_script_sha256',hover_file_sha256(mfilename('fullpath')+".m"));
fid = fopen(fullfile(folder,'matlab_export_validation.json'),'w');
assert(fid>=0,'Cannot write family export validation report.');
closeFile = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(report,PrettyPrint=true));
fprintf('Verified %d refitted models, %d prediction fixtures, max error %.3g.\n', ...
    report.num_segments,report.num_predictions,report.max_absolute_prediction_difference);
end
