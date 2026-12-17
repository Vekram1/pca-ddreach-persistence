function report = validate_hover_dataset(folder, manifest)
%VALIDATE_HOVER_DATASET Read every saved chunk and check integrity/statistics.
arguments
    folder (1,:) char
    manifest (1,1) struct = struct()
end
if isempty(fieldnames(manifest))
    manifest = jsondecode(fileread(fullfile(folder,'manifest.json')));
end
records = manifest.chunks;
assert(numel(unique([records.seed]))==numel(records),'Duplicate chunk seeds.');
total = manifest.training_count+manifest.calibration_count;
initials = zeros(12,total);
noiseSum = zeros(12,1);
noiseSquareSum = zeros(12,1);
noiseCount = 0;
trainSum = zeros(12,101);
trainSquareSum = zeros(12,101);
trainMin = inf(12,101);
trainMax = -inf(12,101);
actualTrain = 0;
actualCalibration = 0;
offset = 0;
root = fileparts(fileparts(mfilename('fullpath')));
if isfield(manifest,'parts')
    for p = 1:numel(manifest.parts)
        part = manifest.parts(p);
        assert(strcmp(hover_file_sha256(fullfile(folder,part.config_file)),part.config_sha256));
        config = jsondecode(fileread(fullfile(folder,part.config_file)));
        checkSources(config.source_files,root);
    end
else
    configFile = fullfile(folder,'dataset_config.json');
    assert(strcmp(hover_file_sha256(configFile),manifest.config_sha256));
    config = jsondecode(fileread(configFile));
    checkSources(config.source_files,root);
end
for i = 1:numel(records)
    r = records(i);
    filename = fullfile(folder,r.file);
    assert(strcmp(hover_file_sha256(filename),r.file_sha256),'Chunk hash mismatch: %s',r.file);
    loaded = load(filename,'samples');
    s = loaded.samples;
    n = r.num_trajectories;
    assert(isequal(size(s.initial_states),[12,n]));
    assert(size(s.states,1)==12 && size(s.states,2)==101 && size(s.states,3)==n);
    assert(size(s.controls,1)==3 && size(s.controls,2)==100 && size(s.controls,3)==n);
    assert(size(s.derivative_noise,1)==12 && size(s.derivative_noise,2)==100 && size(s.derivative_noise,3)==n);
    assert(all(isfinite(s.states),'all') && all(isfinite(s.controls),'all') && all(isfinite(s.derivative_noise),'all'));
    assert(isequal(s.time,(0:100)*0.05));
    assert(isequal(reshape(s.states(:,1,:),12,[]),s.initial_states));
    assert(all(abs(s.initial_states(1:6,:))<=0.2,'all') && all(s.initial_states(7:12,:)==0,'all'));
    assert(s.metadata.seed==r.seed && strcmp(s.metadata.dataset_role,r.split));
    if isfield(r,'config_sha256')
        expectedConfig = r.config_sha256;
    else
        expectedConfig = manifest.config_sha256;
    end
    assert(strcmp(s.metadata.config_sha256,expectedConfig));
    initials(:,offset+(1:n)) = s.initial_states;
    offset = offset+n;
    draws = reshape(s.derivative_noise,12,[]);
    noiseSum = noiseSum+sum(draws,2);
    noiseSquareSum = noiseSquareSum+sum(draws.^2,2);
    noiseCount = noiseCount+size(draws,2);
    if strcmp(r.split,'train')
        actualTrain = actualTrain+n;
        trainSum = trainSum+sum(s.states,3);
        trainSquareSum = trainSquareSum+sum(s.states.^2,3);
        trainMin = min(trainMin,min(s.states,[],3));
        trainMax = max(trainMax,max(s.states,[],3));
    elseif strcmp(r.split,'calibration')
        actualCalibration = actualCalibration+n;
    else
        error('hover:UnknownSplit','Unexpected split %s.',r.split);
    end
end
assert(offset==total && actualTrain==manifest.training_count && actualCalibration==manifest.calibration_count);
uniqueInitials = size(unique(initials(1:6,:)','rows'),1);
assert(uniqueInitials==total,'Duplicated initial states across dataset splits.');
noiseMean = noiseSum/noiseCount;
noiseSD = sqrt(max(0,noiseSquareSum/noiseCount-noiseMean.^2));
expectedSD = [0.05*ones(6,1);0.01*ones(6,1)];
if total>=1000
    assert(all(abs(noiseSD-expectedSD)./expectedSD<0.02),'Noise scale differs from configuration by more than 2%%.');
end
trainMean = trainSum/actualTrain;
report = struct('status','verified','training_count',actualTrain, ...
    'calibration_count',actualCalibration,'unique_initial_states',uniqueInitials, ...
    'all_chunk_hashes_verified',true,'source_hashes_verified',true, ...
    'finite_values_verified',true,'time_zero_verified',true, ...
    'noise_draws_per_state',noiseCount,'noise_mean',noiseMean, ...
    'noise_standard_deviation',noiseSD, ...
    'initial_state_mean',mean(initials,2),'initial_state_standard_deviation',std(initials,0,2), ...
    'time',(0:100)*0.05,'training_mean',trainMean, ...
    'training_standard_deviation',sqrt(max(0,trainSquareSum/actualTrain-trainMean.^2)), ...
    'training_min',trainMin,'training_max',trainMax, ...
    'paper_timing_confirmed',false);
fprintf('Verified %d saved trajectories across %d chunks; no repeated initial states.\n',total,numel(records));
end

function checkSources(sources,root)
for i = 1:numel(sources)
    assert(strcmp(hover_file_sha256(fullfile(root,sources(i).path)),sources(i).sha256), ...
        'Simulation source changed: %s',sources(i).path);
end
end
