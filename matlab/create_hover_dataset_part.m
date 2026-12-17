function create_hover_dataset_part(partIndex)
%CREATE_HOVER_DATASET_PART Run one of four independent local batch processes.
arguments
    partIndex (1,1) double {mustBeMember(partIndex,1:4)}
end
root = fileparts(fileparts(mfilename('fullpath')));
outputDir = fullfile(root,'data','generated','hover_exp1_v1',sprintf('part_%02d',partIndex));
generate_hover_dataset(outputDir,10500,5000,1000,0,1000*partIndex);
end
