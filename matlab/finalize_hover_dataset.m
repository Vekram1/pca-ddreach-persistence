function manifest = finalize_hover_dataset(folder, trainingCount, calibrationCount)
%FINALIZE_HOVER_DATASET Validate and join the four independently seeded parts.
arguments
    folder (1,:) char = ''
    trainingCount (1,1) double {mustBePositive,mustBeInteger} = 42000
    calibrationCount (1,1) double {mustBePositive,mustBeInteger} = 20000
end
root = fileparts(fileparts(mfilename('fullpath')));
if isempty(folder), folder = fullfile(root,'data','generated','hover_exp1_v1'); end
records = {};
parts = struct([]);
for p = 1:4
    prefix = sprintf('part_%02d',p);
    part = jsondecode(fileread(fullfile(folder,prefix,'manifest.json')));
    assert(strcmp(part.status,'complete') && part.training_count==trainingCount/4 && part.calibration_count==calibrationCount/4);
    parts(p).config_file = [prefix,'/dataset_config.json'];
    parts(p).config_sha256 = part.config_sha256;
    for i = 1:numel(part.chunks)
        r = part.chunks(i);
        r.file = [prefix,'/',r.file];
        r.config_sha256 = part.config_sha256;
        records{end+1} = r; %#ok<AGROW>
    end
end
records = [records{:}];
manifest = struct('schema_version',1,'status','complete', ...
    'dataset_kind','reconstruction_with_documented_timing_assumption', ...
    'training_count',trainingCount,'calibration_count',calibrationCount, ...
    'worker_processes',4,'parts',parts,'chunks',records);
report = validate_hover_dataset(folder,manifest);
writeJson(fullfile(folder,'validation_report.json'),report);
manifest.validation_report_sha256 = hover_file_sha256(fullfile(folder,'validation_report.json'));
writeJson(fullfile(folder,'manifest.json'),manifest);
fprintf('Finalized full dataset at %s\n',folder);
end

function writeJson(filename,value)
fid = fopen([filename,'.partial'],'w');
assert(fid>=0,'Cannot write manifest.');
closeFile = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(value,PrettyPrint=true));
clear closeFile;
movefile([filename,'.partial'],filename);
end
