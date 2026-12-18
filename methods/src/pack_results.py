"""Copy an explicit, immutable set of results into a verified local-transfer bundle."""
from pathlib import Path
import hashlib,json,tarfile,sys
b=Path(__file__).resolve().parents[1]
def digest(p):
    with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
tag=sys.argv[1]
dest=b/'records'/(tag+'.tar')
assert tag.isidentifier() and not dest.exists()
hashes=[]
with tarfile.open(dest,'w') as tf:
    for file in sys.argv[2:]:
        path=b/file
        assert path.resolve().is_relative_to(b) and path.exists()
        for k in sorted(path.rglob('*')) if path.is_dir() else (path,):
            if k.is_file():
                assert not k.is_symlink()
                rel=k.relative_to(b).as_posix()
                tf.add(k,arcname=rel)
                hashes.append(digest(k)+'  '+rel)
audit=dest.with_suffix('.sha256')
audit.write_text('\n'.join(hashes)+'\n')
print('PACKED',tag,len(hashes),dest.stat().st_size,digest(dest),digest(audit),flush=True)
