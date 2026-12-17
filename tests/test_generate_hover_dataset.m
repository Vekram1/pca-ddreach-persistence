function tests = test_generate_hover_dataset
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
root = fileparts(fileparts(mfilename('fullpath')));
testCase.TestData.oldPath = path;
addpath(fullfile(root,'matlab'));
end

function teardownOnce(testCase)
path(testCase.TestData.oldPath);
end

function testSavesDisjointSplitsAndResumesWithoutRewriting(testCase)
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder,'s'));
first = generate_hover_dataset(folder,3,2,2,0);
verifyEqual(testCase,first.status,'complete');
assert(isfile(fullfile(folder,'manifest.json')), 'A completed dataset needs its manifest.');
verifyEqual(testCase,first.training_count,3);
verifyEqual(testCase,first.calibration_count,2);
verifyEqual(testCase,numel(first.chunks),3);
verifyEqual(testCase,numel(unique([first.chunks.seed])),3);
train = load(fullfile(folder,first.chunks(1).file),'samples');
cal = load(fullfile(folder,first.chunks(3).file),'samples');
verifyNotEqual(testCase,train.samples.initial_states(:,1),cal.samples.initial_states(:,1));
hashes = {first.chunks.file_sha256};
second = generate_hover_dataset(folder,3,2,2,0);
verifyEqual(testCase,{second.chunks.file_sha256},hashes);
verifyTrue(testCase,all([second.chunks.reused]));
report = validate_hover_dataset(folder);
verifyEqual(testCase,report.status,'verified');
verifyEqual(testCase,report.training_count,3);
verifyEqual(testCase,report.calibration_count,2);
verifyEqual(testCase,report.unique_initial_states,5);
end

function testProcessPartitionsUseDifferentSeeds(testCase)
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder,'s'));
first = generate_hover_dataset(fullfile(folder,'one'),1,1,1,0,1000);
second = generate_hover_dataset(fullfile(folder,'two'),1,1,1,0,2000);
verifyEmpty(testCase,intersect([first.chunks.seed],[second.chunks.seed]));
end

function testFinalizesFourPartDataset(testCase)
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder,'s'));
for part = 1:4
    generate_hover_dataset(fullfile(folder,sprintf('part_%02d',part)),3,2,2,0,1000*part);
end
manifest = finalize_hover_dataset(folder,12,8);
verifyEqual(testCase,manifest.status,'complete');
verifyEqual(testCase,numel(manifest.chunks),12);
report = jsondecode(fileread(fullfile(folder,'validation_report.json')));
verifyEqual(testCase,report.unique_initial_states,20);
verifyEqual(testCase,report.training_count,12);
verifyEqual(testCase,report.calibration_count,8);
end

function testResumeRejectsChangedConfigAndChangedChunk(testCase)
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder,'s'));
manifest = generate_hover_dataset(folder,1,1,1,0);
verifyError(testCase,@() generate_hover_dataset(folder,2,1,1,0), ...
    'hover:DatasetConfigMismatch');
filename = fullfile(folder,manifest.chunks(1).file);
loaded = load(filename,'samples');
samples = loaded.samples;
samples.states(1,3,1) = samples.states(1,3,1)+1e-5;
save(filename,'samples','-v7');
changedHash = hover_file_sha256(filename);
verifyError(testCase,@() generate_hover_dataset(folder,1,1,1,0), ...
    'hover:ChunkChecksumMismatch');
verifyEqual(testCase,hover_file_sha256(filename),changedHash);
end
