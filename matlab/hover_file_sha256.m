function digest = hover_file_sha256(filename)
%HOVER_FILE_SHA256 Hash an artifact without loading the whole file in memory.
fid = fopen(filename,'rb');
assert(fid >= 0,'Cannot read %s.',filename);
closeFile = onCleanup(@() fclose(fid));
md = java.security.MessageDigest.getInstance('SHA-256');
while ~feof(fid)
    bytes = fread(fid,1024*1024,'*uint8');
    md.update(typecast(bytes,'int8'));
end
digest = lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2)',1,[]));
end
