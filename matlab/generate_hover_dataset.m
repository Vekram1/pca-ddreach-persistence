function manifest = generate_hover_dataset(outputDir, trainCount, calibrationCount, chunkSize, numWorkers, seedOffset)
%GENERATE_HOVER_DATASET Save independently seeded, restartable dataset splits.
arguments
    outputDir (1,:) char
    trainCount (1,1) double {mustBeInteger,mustBePositive} = 42000
    calibrationCount (1,1) double {mustBeInteger,mustBePositive} = 20000
    chunkSize (1,1) double {mustBeInteger,mustBePositive} = 1000
    numWorkers (1,1) double {mustBeInteger,mustBeNonnegative} = 0
    seedOffset (1,1) double {mustBeInteger,mustBeNonnegative} = 0
end
root = fileparts(fileparts(mfilename('fullpath')));
if ~isfolder(outputDir), mkdir(outputDir); end
sources = {'matlab/generate_hover_samples.m','matlab/hover_controller_output.m', ...
    'third_party/ddreach/hover/Quad_12.m','third_party/ddreach/hover/NN.m', ...
    'third_party/ddreach/hover/sigmoid.m','third_party/ddreach/hover/Control.mat'};
for i = 1:numel(sources)
    sourceRecords(i) = struct('path',sources{i}, ...
        'sha256',hover_file_sha256(fullfile(root,sources{i}))); %#ok<AGROW>
end
plan = struct('schema_version',1,'training_count',trainCount, ...
    'calibration_count',calibrationCount,'chunk_size',chunkSize, ...
    'training_seed_base',420000+seedOffset,'calibration_seed_base',620000+seedOffset, ...
    'recording_interval_seconds',0.05,'horizon_steps',100, ...
    'controller_and_noise_update_seconds',0.05, ...
    'noise_convention','Gaussian derivative noise held through each integration interval', ...
    'noise_standard_deviations',[0.05*ones(1,6),0.01*ones(1,6)], ...
    'solver','ode45','relative_tolerance',1e-6,'absolute_tolerance',1e-9, ...
    'rng','mt19937ar','source_files',sourceRecords, ...
    'status','frozen_reconstruction_configuration', ...
    'paper_timing_confirmed',false, ...
    'timing_decision','Use 0.05 s recording/control/noise intervals; exact published update schedule remains unknown');
configFile = fullfile(outputDir,'dataset_config.json');
if isfile(configFile)
    existing = jsondecode(fileread(configFile));
    if ~strcmp(jsonencode(existing),jsonencode(plan))
        error('hover:DatasetConfigMismatch','Existing dataset configuration differs. Use another output directory.');
    end
else
    writeJson(configFile,plan);
end
configHash = hover_file_sha256(configFile);

tasks = struct('split',{},'count',{},'seed',{},'file',{});
splits = {'train','calibration'};
counts = [trainCount,calibrationCount];
bases = [plan.training_seed_base,plan.calibration_seed_base];
for s = 1:2
    splitDir = fullfile(outputDir,splits{s});
    if ~isfolder(splitDir), mkdir(splitDir); end
    for c = 1:ceil(counts(s)/chunkSize)
        tasks(end+1) = struct('split',splits{s}, ...
            'count',min(chunkSize,counts(s)-(c-1)*chunkSize), ...
            'seed',bases(s)+c,'file',sprintf('%s/chunk_%03d.mat',splits{s},c)); %#ok<AGROW>
    end
end
assert(numel(unique([tasks.seed]))==numel(tasks),'Dataset chunk seeds overlap.');
records = cell(1,numel(tasks));
started = tic;
if numWorkers > 0
    pool = gcp('nocreate');
    if isempty(pool)
        pool = parpool('Processes',numWorkers);
        closePool = onCleanup(@() delete(pool));
    end
    actualWorkers = pool.NumWorkers;
    queue = parallel.pool.DataQueue;
    afterEach(queue,@(message) fprintf('%s\n',message));
    parfor i = 1:numel(tasks)
        records{i} = saveChunk(outputDir,tasks(i),configHash);
        send(queue,sprintf('Completed %s: %d trajectories (reused=%d)', ...
            tasks(i).file,tasks(i).count,records{i}.reused));
    end
else
    actualWorkers = 0;
    for i = 1:numel(tasks)
        records{i} = saveChunk(outputDir,tasks(i),configHash);
        fprintf('Completed %s: %d trajectories (reused=%d)\n', ...
            tasks(i).file,tasks(i).count,records{i}.reused);
    end
end
records = [records{:}];
assert(sum([records(strcmp({records.split},'train')).num_trajectories])==trainCount);
assert(sum([records(strcmp({records.split},'calibration')).num_trajectories])==calibrationCount);
manifest = struct('schema_version',1,'status','complete', ...
    'dataset_kind','reconstruction_with_documented_timing_assumption', ...
    'config_sha256',configHash,'training_count',trainCount, ...
    'calibration_count',calibrationCount,'workers',actualWorkers, ...
    'elapsed_seconds',toc(started),'chunks',records);
writeJson(fullfile(outputDir,'manifest.json'),manifest);
fprintf('Dataset complete: %d training + %d calibration trajectories.\n',trainCount,calibrationCount);
end

function record = saveChunk(outputDir,task,configHash)
filename = fullfile(outputDir,task.file);
recordFile = [filename,'.json'];
if isfile(filename)
    loaded = load(filename,'samples');
    validateChunk(loaded.samples,task,configHash);
    digest = hover_file_sha256(filename);
    if isfile(recordFile)
        record = jsondecode(fileread(recordFile));
        if ~strcmp(record.file_sha256,digest)
            error('hover:ChunkChecksumMismatch','Checksum mismatch: %s',filename);
        end
    else
        record = chunkRecord(task,digest,NaN);
        writeJson(recordFile,record);
    end
    record.reused = true;
    return;
end
started = tic;
samples = generate_hover_samples(task.count,task.seed);
samples.metadata.status = 'reconstruction_dataset_with_documented_timing_assumption';
samples.metadata.dataset_role = task.split;
samples.metadata.config_sha256 = configHash;
validateChunk(samples,task,configHash);
partial = [filename,'.partial.mat'];
save(partial,'samples','-v7');
loaded = load(partial,'samples');
assert(isequaln(loaded.samples,samples),'Serialized chunk did not round-trip exactly.');
movefile(partial,filename);
record = chunkRecord(task,hover_file_sha256(filename),toc(started));
writeJson(recordFile,record);
end

function record = chunkRecord(task,digest,runtime)
record = struct('split',task.split,'file',task.file,'seed',task.seed, ...
    'num_trajectories',task.count,'file_sha256',digest, ...
    'runtime_seconds',runtime,'reused',false);
end

function validateChunk(samples,task,configHash)
valid = isstruct(samples) && isequal(size(samples.initial_states),[12,task.count]) ...
    && size(samples.states,1)==12 && size(samples.states,2)==101 ...
    && size(samples.states,3)==task.count ...
    && isequal(samples.time,(0:100)*0.05) ...
    && all(isfinite(samples.states),'all') ...
    && all(isfinite(samples.controls),'all') ...
    && all(isfinite(samples.derivative_noise),'all') ...
    && all(abs(samples.initial_states(1:6,:))<=0.2,'all') ...
    && all(samples.initial_states(7:12,:)==0,'all') ...
    && isequal(reshape(samples.states(:,1,:),12,[]),samples.initial_states) ...
    && samples.metadata.seed==task.seed ...
    && strcmp(samples.metadata.dataset_role,task.split) ...
    && strcmp(samples.metadata.config_sha256,configHash);
if ~valid
    error('hover:InvalidChunk','Invalid dataset chunk: %s',task.file);
end
end

function writeJson(filename,value)
partial = [filename,'.partial'];
fid = fopen(partial,'w');
assert(fid>=0,'Cannot write %s.',partial);
closeFile = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(value,PrettyPrint=true));
clear closeFile;
movefile(partial,filename);
end
