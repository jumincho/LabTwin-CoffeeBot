"""Check the original two files and optionally assemble the course ZIP in build/."""
from pathlib import Path
import argparse
import hashlib
import zipfile
import shutil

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


def check_final():
    directory = ROOT / 'final'
    entries = [line.split() for line in (directory/'SHA256SUMS').read_text().splitlines()]
    archive = directory / '202655251_hw2.zip'
    if entries[0] != [sha(archive), archive.name]:
        raise ValueError('Unexpected final submission')
    with zipfile.ZipFile(archive) as z:
        if z.namelist() != ['202655251_report.pdf','202655251_before_after.mp4'] or z.testzip() is not None:
            raise ValueError('Invalid ZIP')
        for i, name in enumerate(z.namelist(), 1):
            if entries[i] != [hashlib.sha256(z.read(name)).hexdigest(), name]:
                raise ValueError(name)
    print('Final ZIP and both files verified.')
    return archive


def pack(files):
    out = ROOT / 'build/previous/202655251_hw2.zip'
    out.parent.mkdir(parents=True, exist_ok=True)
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
    parser.add_argument('--previous', action='store_true', help='Rebuild the previous version')
    args = parser.parse_args()
    source = check()
    print('Original PDF and MP4 verified.')
    final = check_final()
    if args.previous:
        pack(source)
    if args.zip:
        folder = ROOT / 'build'
        folder.mkdir(exist_ok=True)
        out = folder / final.name
        shutil.copyfile(final, out)
        if sha(out) != sha(final):
            raise ValueError('Copy failed')
        print(out.name, sha(out))
