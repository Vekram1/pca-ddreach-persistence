function create_research_dataset_part(part)
%CREATE_RESEARCH_DATASET_PART Fresh, protocol-bound calibration/test simulation.
arguments
    part (1,1) double {mustBeInteger,mustBeInRange(part,1,4)}
end
root = fileparts(fileparts(mfilename('fullpath')));
protocolFile = fullfile(root,'configs','research_completion_v1.json');
protocol = jsondecode(fileread(protocolFile));
protocolHash = hover_file_sha256(protocolFile);
for j=1:numel(protocol.simulator_sources)
    entry=protocol.simulator_sources(j);
    assert(strcmp(hover_file_sha256(fullfile(root,entry.file)),entry.sha256),'Simulator changed.');
end
for cohort=1:numel(protocol.cohorts)
    plan=protocol.cohorts(cohort);
    folder=fullfile(root,protocol.dataset_folder,plan.name,sprintf('part_%02d',part));
    if ~isfolder(folder), mkdir(folder); end
    config=struct('protocol_sha256',protocolHash,'cohort',plan.name,'role',plan.role, ...
        'part',part,'count',plan.part_count,'seed_base',plan.seed_bases(part));
    configFile=fullfile(folder,'config.json');
    if isfile(configFile)
        assert(isequal(jsondecode(fileread(configFile)),config),'Changed generation config.');
    else
        writeJson(configFile,config);
    end
    records=cell(1,ceil(plan.part_count/protocol.chunk_size));
    for chunk=1:numel(records)
        count=min(protocol.chunk_size,plan.part_count-(chunk-1)*protocol.chunk_size);
        seed=plan.seed_bases(part)+chunk;
        name=sprintf('chunk_%03d.mat',chunk);file=fullfile(folder,name);
        if isfile(file)
            record=jsondecode(fileread([file,'.json']));
            assert(strcmp(record.file_sha256,hover_file_sha256(file)) ...
                && strcmp(record.protocol_sha256,protocolHash) && record.seed==seed ...
                && record.num_trajectories==count && strcmp(record.split,plan.role));
        else
            started=tic;samples=generate_hover_samples(count,seed);
            samples.metadata.dataset_role=plan.role;
            samples.metadata.cohort=plan.name;
            samples.metadata.protocol_sha256=protocolHash;
            save([file,'.partial.mat'],'samples','-v7');movefile([file,'.partial.mat'],file);
            record=struct('split',plan.role,'file',name,'seed',seed, ...
                'num_trajectories',count,'file_sha256',hover_file_sha256(file), ...
                'protocol_sha256',protocolHash,'runtime_seconds',toc(started));
            writeJson([file,'.json'],record);
        end
        records{chunk}=record;
        fprintf('Fresh %s part %d: %d/%d trajectories.\n',plan.name,part, ...
            min(chunk*protocol.chunk_size,plan.part_count),plan.part_count);
    end
    manifest=struct('status','complete','config_sha256',hover_file_sha256(configFile), ...
        'protocol_sha256',protocolHash,'cohort',plan.name,'role',plan.role,'part',part,'chunks',[records{:}]);
    writeJson(fullfile(folder,'manifest.json'),manifest);
end
end

function writeJson(file,value)
fid=fopen([file,'.partial'],'w');assert(fid>=0);
cleanup=onCleanup(@() fclose(fid));fprintf(fid,'%s\n',jsonencode(value,PrettyPrint=true));
clear cleanup;movefile([file,'.partial'],file);
end
