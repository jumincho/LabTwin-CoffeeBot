"""Recreate the main paired comparison from the public episode table (Python + NumPy)."""
from pathlib import Path
from collections import Counter
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
POLICIES = ('before', 'pre', 'warm', 'single', 'blind', 'mix')


def read_csv(name):
    with (HERE / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def compare(family, final, previous):
    # Resample paired differences within family, preserving the original CSV row order.
    diff = final.astype(int) - previous.astype(int)
    rng = np.random.default_rng(981317)
    sums = np.zeros(10000)
    for k in np.unique(family):
        values = diff[family == k]
        sums += rng.choice(values, (len(sums), len(values)), replace=True).sum(axis=1)
    return dict(gained=int(sum(diff > 0)), lost=int(sum(diff < 0)),
                delta_pp=round(float(diff.mean()) * 100, 2),
                ci95_pp=np.round(np.percentile(sums / len(diff), [2.5, 97.5]) * 100, 2).tolist())


def analyze():
    episodes = read_csv('episodes.csv')
    conditions = read_csv('conditions.csv')
    assert len(conditions) == len(episodes) == len({r['id'] for r in episodes}) == 1024
    for ep, sc in zip(episodes, conditions):
        assert ep['id'] == sc['id'] and int(ep['family_no']) == int(sc['family'])
        assert float(ep['target_ml']) == float(sc['fill_ml'])
    def values(field):
        v = np.array([float(row[field]) for row in episodes])
        assert np.all(np.isfinite(v)), field
        return v
    def flag(field):
        v = values(field)
        assert np.isin(v, (0, 1)).all(), field
        return v.astype(bool)
    family = values('family_no').astype(int)
    assert Counter(family) == {i:64 for i in range(16)}
    out = {}
    success = {}
    for key in POLICIES:
        cols = {k:flag(f'{key}_{k}') for k in ('station', 'contact', 'fall', 'drop', 'invalid', 'success')}
        spilled = values(key + '_coffee_loss_ml') > .001
        ok = success[key] = cols['success']
        assert not (ok & (~cols['station'] | cols['contact'] | cols['fall'] | cols['drop'] | cols['invalid'] | spilled)).any()
        out[key] = {k:int(v.sum()) for k,v in cols.items()}
        out[key].update(spill=int(spilled.sum()) if cols['station'].any() else None,
                        percent=round(100 * float(ok.mean()), 2))
    comparisons = {k:compare(family, success['mix'], success[k]) for k in POLICIES[1:-1]}
    by_type = []
    for i in range(16):
        only = family == i
        names = {row['family'] for row in episodes if int(row['family_no']) == i}
        assert len(names) == 1
        by_type.append(dict(family=i, name=names.pop(), n=64, passed=int(success['mix'][only].sum()),
                            contact=int(flag('mix_contact')[only].sum())))
    return dict(conditions=len(episodes), runs=len(episodes)*len(POLICIES), results=out,
                paired_against_mix=comparisons, mix_by_family=by_type)


if __name__ == '__main__':
    result = analyze()
    print(json.dumps(result, ensure_ascii=False, indent=2))
