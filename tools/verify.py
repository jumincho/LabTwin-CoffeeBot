"""Offline checks for the immutable submission, editing tables, result counts and policy exports."""
import csv
import json
import sys
from package import ROOT, check, check_final
sys.path[:0] = [str(ROOT / 'experiments'), str(ROOT / 'methods')]
import analyze
import check as actors


def rows(filename):
    with (ROOT / 'editing' / filename).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def verify():
    if not __debug__:
        raise RuntimeError('Run Python with assertions enabled')
    check_final()
    check()
    actors.check()
    assert analyze.analyze() == json.loads((ROOT/'experiments/summary.json').read_text(encoding='utf8'))
    frames, clips, titles, sounds = map(rows, ['frames.csv','sections.csv','captions.csv','sounds.csv'])
    assert len(frames) == 5000 and len(clips) == 5 and len(titles) == 112
    for track in [titles, clips]:
        n = 0
        for row in track:
            assert int(row['first_frame']) == n < int(row['end_exclusive'])
            n = int(row['end_exclusive'])
        assert n == len(frames)
    for i,f in enumerate(frames):
        sec = clips[int(f['section'])-1]
        a,b = int(sec['first_frame']),int(sec['end_exclusive'])
        assert a <= i < b and int(f['frame']) == i and float(f['movie_s']) == i / 25
        assert int(f['sim_step']) == int(sec['first_sim_step'])+2*(i-a)
        assert int(f['sim_step']) <= int(sec['last_sim_step'])
        assert float(f['sim_s']) == int(f['sim_step']) / 50
        for side in ('left','right'):
            diff = float(f[side+'_brewed_ml']) - float(f[side+'_spilled_ml'])
            assert abs(diff-float(f[side+'_ml'])) < .000002 and diff >= 0
    assert len(sounds)==4208
    assert all(0 <= float(c['movie_s']) < 200 and abs(float(c['pan'])) <= 1 for c in sounds)
    assert [(float(r['movie_s']),float(r['pan'])) for r in sounds if r['layer']=='cup to desk'] == [
        (114.04,.54),(191.86,-.54),(193.46,.54)]
    print('Verified original files, 6144 results, 5000 aligned frames and 4208 sound cues.')


if __name__ == '__main__':
    verify()
