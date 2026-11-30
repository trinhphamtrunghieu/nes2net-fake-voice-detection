"""DDP on CPU (gloo, 2 processes) must take the same optimiser steps as one process."""
import json
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from nes2net import ddp, engine  # noqa: E402


class TinyNet(torch.nn.Module):          # no BatchNorm: per-rank BN statistics would differ on CPU
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.pool = torch.nn.AdaptiveAvgPool1d(64)
        self.fc = torch.nn.Linear(64, 2)

    def forward(self, x):
        return self.fc(self.pool(x.unsqueeze(1)).squeeze(1) * 50)


def _items(tmp):
    from datasets import load_dataset
    from nes2net.data import hf_items
    from test_pipeline import _fake_bench
    ds = load_dataset('parquet', data_files=[_fake_bench(tmp)], split='train')
    return hf_items(ds, lambda r: int(r['label'] == 0), lambda r, j: f'k{j}')


def _run(out, items):
    engine.set_seed(1)
    return engine.train(TinyNet(), items, items, out, epochs=2, lr=1e-2, bs=4, algo=0, val_aug=False,
                        device='cpu', amp=False, workers=0, log_every=1, tb=False)


def _worker(r, world, store, out, tmp):
    dist.init_process_group('gloo', init_method=f'file://{store}', rank=r, world_size=world)
    try:
        assert ddp.world() == 2 and ddp.rank() == r
        _run(out, _items(tmp))
    finally:
        dist.barrier(); dist.destroy_process_group()


def test_ddp_matches_single_process(tmp_path):
    sys.path.insert(0, os.path.dirname(__file__))
    one, two = str(tmp_path / 'one'), str(tmp_path / 'two')
    h1 = _run(one, _items(str(tmp_path)))
    mp.spawn(_worker, args=(2, str(tmp_path / 'store'), two, str(tmp_path)), nprocs=2, join=True)
    h2 = json.load(open(os.path.join(two, 'history.json')))
    assert [h['epoch'] for h in h2] == [1, 2]
    for a, b in zip(h1, h2):             # exact global weighted loss + sharded validation
        for k in ('train_loss', 'val_loss_wo_aug', 'val_eer_wo_aug'):
            assert abs(a[k] - b[k]) < 1e-5, (k, a[k], b[k])
    s1 = torch.load(os.path.join(one, 'last_state.pth'), weights_only=False)['model']
    s2 = torch.load(os.path.join(two, 'last_state.pth'), weights_only=False)['model']
    for k in s1:
        assert torch.allclose(s1[k], s2[k], atol=1e-6), k


def test_epoch_sampler_shards_round_robin():
    full = engine.EpochSampler(22, 3).order(2)
    parts = []
    for r in (0, 1):
        s = engine.EpochSampler(22, 3, r, 2); s.set_epoch(2)
        parts.append(list(s))
        s.set_epoch(2, skip=4)                                   # resumed after 4 samples
        assert list(s) == full[4:][r:18:2] and len(s) == 9
    assert sorted(parts[0] + parts[1]) == sorted(full)
    # global batch k (bs 4 -> 2 per rank) holds exactly the 1-GPU batch k
    for k in range(5):
        assert sorted(parts[0][2 * k:2 * k + 2] + parts[1][2 * k:2 * k + 2]) == sorted(full[4 * k:4 * k + 4])


def test_shard_sampler_covers_all_once():
    a, b = ddp.ShardSampler(7, 0, 2), ddp.ShardSampler(7, 1, 2)
    assert sorted(list(a) + list(b)) == list(range(7)) and len(a) == 4 and len(b) == 3
    assert ddp.wanted('auto', 2) == 2 and ddp.wanted(False, 2) == 1 and ddp.wanted(4, 2) == 2
