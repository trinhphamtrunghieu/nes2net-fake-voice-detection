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
