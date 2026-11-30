import os, sys
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from nes2net import vi_bench as V


def test_items_and_summary(tmp_path):
    r = np.random.default_rng(0)
    rows = [{'id': str(i), 'audio': (r.standard_normal(16000) * 0.05).astype(np.float32)} for i in range(6)]
    paths = {}
    for s in ('mms', 'edge_f'):
        d = tmp_path / s; d.mkdir()
        paths[s] = {}
        for row in rows:
            p = d / f'{row["id"]}.flac'; sf.write(p, (r.standard_normal(16000) * 0.2).astype(np.float32), 16000)
            paths[s][row['id']] = str(p)
    items = V.make_items(rows, paths)
    assert len(items) == 18 and sum(it.label for it in items) == 6
    scores = {it.key: (1.0 if it.label else -1.0) for it in items}
    out = V.summarize(scores, items)
    assert out['mms']['eer'] == 0 and out['pooled_held_out']['n'] == 6 and out['pooled_seen']['n'] == 6
    scores = {it.key: (-1.0 if it.label else 1.0) for it in items}
    assert V.summarize(scores, items)['pooled_all']['eer'] == 100
    normed = V.make_items(rows, paths, norm=True)
    assert len(normed) == len(items)


def test_vi_track_split_and_variants():
    from nes2net import vi_track as T
    sp = [T.split_of(f'id{i:05d}') for i in range(2000)]
    assert all(s in ('train', 'dev', 'test') for s in sp)
    assert T.split_of('id00007') == T.split_of('id00007')              # stable
    frac = {s: sp.count(s) / len(sp) for s in ('train', 'dev', 'test')}
    assert 0.65 < frac['train'] < 0.75 and 0.07 < frac['dev'] < 0.13 and 0.16 < frac['test'] < 0.24
    assert T.VARIANTS['V0']['bn_recal_batches'] == 0 and T.VARIANTS['V1']['bn_recal_batches'] > 0
    assert T.VARIANTS['V2']['multi_bona'] and not T.VARIANTS['V1']['multi_bona']


def test_summary_without_attack_meta():
    from nes2net.data import Item
    items = [Item('a', None, 1, {}), Item('b', None, 0, None), Item('c', None, 0, {'attack': 'x'})]
    out = V.summarize({'a': 1.0, 'b': -1.0, 'c': -2.0}, items)
    assert out['spoof']['eer'] == 0 and out['x']['eer'] == 0


def test_wise_state_interpolates_floats_keeps_ints():
    import torch
    from nes2net.vi_track import wise_state, VARIANTS
    ft = {'w': torch.ones(3), 'n': torch.tensor(7)}
    orig = {'w': torch.zeros(3), 'n': torch.tensor(1)}
    out = wise_state(ft, orig, 0.25)
    assert torch.allclose(out['w'], torch.full((3,), 0.25)) and int(out['n']) == 7
    assert VARIANTS['V0b']['freeze_ssl'] is True
