function tests = test_generate_hover_evaluation
tests = functiontests(localfunctions);
end
function setupOnce(testCase)
testCase.TestData.previousPath = path;
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'matlab'));
testCase.TestData.folder = tempname;
mkdir(testCase.TestData.folder);
end
function testSeparateRoleAndVerifiedResume(testCase)
folder = fullfile(testCase.TestData.folder,'dataset');
first = generate_hover_evaluation(folder,2,1,821000);
verifyEqual(testCase,first.evaluation_count,2);
verifyEqual(testCase,numel(first.chunks),2);
verifyEqual(testCase,{first.chunks.split},{'evaluation','evaluation'});
verifyEqual(testCase,[first.chunks.seed],[821001,821002]);
second = generate_hover_evaluation(folder,2,1,821000);
verifyEqual(testCase,{first.chunks.file_sha256},{second.chunks.file_sha256});
verifyError(testCase,@() generate_hover_evaluation(folder,3,1,821000),'hover:DatasetConfigMismatch');
end
function teardownOnce(testCase)
path(testCase.TestData.previousPath);
rmdir(testCase.TestData.folder,'s');
end
