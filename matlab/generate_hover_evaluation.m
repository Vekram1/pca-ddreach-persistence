function manifest = generate_hover_evaluation(outputDir,count,chunkSize,seedBase)
%GENERATE_HOVER_EVALUATION Separate seeded evaluation data; no fitting samples.
arguments
    outputDir (1,:) char
    count (1,1) double {mustBeInteger,mustBePositive} = 30000
    chunkSize (1,1) double {mustBeInteger,mustBePositive} = 1000
    seedBase (1,1) double {mustBeInteger,mustBePositive} = 820000
end
root = fileparts(fileparts(mfilename('fullpath')));
sources = {'matlab/generate_hover_samples.m','matlab/hover_controller_output.m', ...
    'third_party/ddreach/hover/Quad_12.m','third_party/ddreach/hover/Control.mat', ...
    'matlab/generate_hover_evaluation.m'};
for j=1:numel(sources)
    hashes(j) = struct('file',sources{j},'sha256',hover_file_sha256(fullfile(root,sources{j}))); %#ok<AGROW>
end
config = struct('role','evaluation','evaluation_count',count,'chunk_size',chunkSize, ...
    'seed_base',seedBase,'sources',hashes, ...
    'family_manifest_sha256',hover_file_sha256(fullfile(root,'output','training','hover_family_v2','manifest.json')), ...
    'calibration_report_sha256',hover_file_sha256(fullfile(root,'output','calibration', ...
    'hover_family_v2_delta_0.9999_tau_0','report.json')));
if ~isfolder(outputDir), mkdir(outputDir); end
configFile = fullfile(outputDir,'config.json');
if isfile(configFile)
    assert(strcmp(jsonencode(jsondecode(fileread(configFile))),jsonencode(config)), ...
        'hover:DatasetConfigMismatch','Evaluation configuration changed.');
else
    writeJson(configFile,config);
end
configHash = hover_file_sha256(configFile);
records = cell(1,ceil(count/chunkSize));
started = tic;
for j=1:numel(records)
    n = min(chunkSize,count-(j-1)*chunkSize);
    seed = seedBase+j;
    name = sprintf('chunk_%03d.mat',j);
    file = fullfile(outputDir,name);
    recordFile = [file,'.json'];
    if isfile(file)
        entry = jsondecode(fileread(recordFile));
        assert(strcmp(entry.file_sha256,hover_file_sha256(file)) && entry.seed==seed ...
            && entry.num_trajectories==n && strcmp(entry.config_sha256,configHash));
    else
        timer = tic;
        samples = generate_hover_samples(n,seed);
        samples.metadata.dataset_role = 'evaluation';
        samples.metadata.config_sha256 = configHash;
        save([file,'.partial.mat'],'samples','-v7');
        movefile([file,'.partial.mat'],file);
        entry = struct('split','evaluation','file',name,'seed',seed, ...
            'num_trajectories',n,'file_sha256',hover_file_sha256(file), ...
            'config_sha256',configHash,'runtime_seconds',toc(timer));
        writeJson(recordFile,entry);
    end
    records{j} = entry;
    fprintf('Evaluation seed %d: completed %d/%d trajectories.\n',seed,min(j*chunkSize,count),count);
end
manifest = struct('status','complete','role','evaluation','evaluation_count',count, ...
    'config_sha256',configHash,'chunks',[records{:}],'runtime_seconds',toc(started));
writeJson(fullfile(outputDir,'manifest.json'),manifest);
end

function writeJson(file,value)
fid = fopen([file,'.partial'],'w'); assert(fid>=0);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(value,PrettyPrint=true));
clear cleanup;
movefile([file,'.partial'],file);
end
