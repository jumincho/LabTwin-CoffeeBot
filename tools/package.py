"""Check the original two files and optionally assemble the course ZIP in build/."""
from pathlib import Path
import argparse
import hashlib
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check():
    files = []
    for line in (ROOT / 'submission/SHA256SUMS').read_text().splitlines():
        digest, name = line.split()
        p = ROOT / 'submission' / name
        if sha(p) != digest:
            raise ValueError(f'Original changed: {name}')
        files.append(p)
    if len(files) != 2 or [f.suffix for f in files] != ['.pdf','.mp4']:
        raise ValueError('Expected one PDF followed by one MP4')
    return files


def pack(files):
    out = ROOT / 'build/202655251_hw2.zip'
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, 'w') as z:
        for p, stamp in zip(files, [(2026,12,18,20,8,48), (2026,12,18,20,11,2)]):
            item = zipfile.ZipInfo(p.name, stamp)
            item.create_system = 0
            item.external_attr = 0x81b60000
            item.compress_type = zipfile.ZIP_DEFLATED if p.suffix == '.pdf' else zipfile.ZIP_STORED
            z.writestr(item, p.read_bytes())
    with zipfile.ZipFile(out) as z:
        if z.namelist() != [p.name for p in files] or z.testzip() is not None:
            raise ValueError('Archive check failed')
        for p in files:
            if hashlib.sha256(z.read(p.name)).hexdigest() != sha(p):
                raise ValueError(p.name)
    print(out.name, sha(out))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--zip', action='store_true')
    args = parser.parse_args()
    source = check()
    print('Original PDF and MP4 verified.')
    if args.zip:
        pack(source)
