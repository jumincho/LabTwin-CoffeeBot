"""Demux, crop the paired comparison for a new layout, or replace a stereo soundtrack."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
from package import check, ROOT

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('task', choices=['audio', 'panels', 'preview', 'remix'])
    cli.add_argument('--sound', type=Path, help='A replacement 200-second track')
    args = cli.parse_args()
    ff = os.getenv('FFMPEG') or shutil.which('ffmpeg')
    if not ff:
        cli.error('Install FFmpeg or set FFMPEG to the executable path.')
    _, film = check()
    out = ROOT / 'build'
    out.mkdir(exist_ok=True)
    cmd = [ff, '-nostdin', '-hide_banner', '-v', 'error', '-xerror', '-y', '-i', film]
    if args.task == 'audio':
        cmd += ['-map','0:a:0','-c:a','copy',out/'mix.m4a',
                '-map','0:v:0','-c:v','copy',out/'silent.mp4']
    elif args.task in ('panels','preview'):
        for x,side in [(20,'left'),(972,'right')]:
            # Keep the original even chroma grid. Retain one row of border above each panel.
            crop = f'crop=928:650:{x}:174'
            if args.task == 'preview':
                cmd += ['-map','0:v:0','-an','-ss','183.48','-vf',crop,'-frames:v','1',out/f'{side}.png']
            else:
                cmd += ['-map','0:v:0','-an','-vf',crop,'-c:v','ffv1','-level','3',out/f'{side}.mkv']
    else:
        if not args.sound or not args.sound.is_file():
            cli.error('remix needs --sound')
        custom = out / 'new-mix.mp4'
        if args.sound.resolve() == custom.resolve():
            cli.error('Choose a separate input file.')
        cmd += ['-i',args.sound,'-map','0:v:0','-map','1:a:0','-c:v','copy',
                '-af','apad,atrim=duration=200','-ac','2','-ar','48000',
                '-c:a','aac','-b:a','224k','-movflags','+faststart',custom]
    subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
