"""Replay the randomized evaluation inputs and check all three actor heads on a CPU."""
from pathlib import Path
import csv
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'src'))
from scenario_draws import suite, COLS


def reconstruct():
    group = np.repeat(np.arange(16), 64)
    np.random.default_rng(97721).shuffle(group)
    return suite(len(group), 57721, 'hard', group)


def predict(params, observations):
    """Mean raw action before task clipping, changes of units or command filtering."""
    x = np.asarray(observations, dtype=np.float32)
    for i in range(3):
        x = x @ params[f'w{i}'].T + params[f'b{i}']
        if i < 2:
            x = np.tanh(x)
    return x


def check():
    table = HERE.parent / 'experiments/conditions.csv'
    with table.open(encoding='utf-8-sig') as f:
        assert next(csv.reader(f)) == COLS
    observed = np.loadtxt(table, delimiter=',', skiprows=1, encoding='utf-8-sig')
    np.testing.assert_allclose(reconstruct(), observed, rtol=1e-12, atol=1e-12)
    print('Recreated', *observed.shape)
    for n in ['operate','navigate','place']:
        with np.load(HERE / 'actors' / (n+'.npz'), allow_pickle=False) as data:
            raw = predict(data, data['test_x'])
            np.testing.assert_allclose(raw, data['test_y'], rtol=2e-5, atol=2e-5)
            print(n, data['test_x'].shape[1], 'inputs', raw.shape[1], 'outputs',
                  'max error', float(abs(raw-data['test_y']).max()))


if __name__ == '__main__':
    check()
