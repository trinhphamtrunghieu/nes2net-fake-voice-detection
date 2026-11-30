"""Multi-GPU training (DistributedDataParallel, one process per GPU) for Kaggle T4 x2 and similar.

``run.train`` launches ``torchrun --standalone --nproc_per_node=N -m nes2net.ddp <job.json>`` when
``B.ddp`` allows it and more than one GPU is visible; each process rebuilds the Env for its own GPU
and calls ``run.train`` again, which then sees an initialised process group and trains as one rank.

The recipe is unchanged: the global batch stays ``B.bs`` (each GPU takes bs / N), the weighted CE is
normalised over the whole global batch, BatchNorm is synchronised across GPUs (SyncBatchNorm), and
the shuffle order is the single-GPU (seed, epoch) order dealt out round-robin, so one optimiser step
sees exactly the same utterances as on one GPU.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import timedelta

import torch
import torch.distributed as dist


def active() -> bool:
    return dist.is_available() and dist.is_initialized()


def rank() -> int:
    return dist.get_rank() if active() else 0


def world() -> int:
    return dist.get_world_size() if active() else 1


def is_main() -> bool:
    return rank() == 0


def barrier():
    if active():
        dist.barrier()


def all_reduce_sum(*vals, device='cpu'):
    """Sum python floats across ranks (identity when not distributed)."""
    if not active():
        return vals if len(vals) > 1 else vals[0]
    t = torch.tensor([float(v) for v in vals], dtype=torch.float64, device=device)
    dist.all_reduce(t)
    out = tuple(t.tolist())
    return out if len(out) > 1 else out[0]


def any_true(flag: bool, device='cpu') -> bool:
    """True on every rank if any rank says True (keeps ranks in lock-step on time-budget stops)."""
    if not active():
        return bool(flag)
    t = torch.tensor([1 if flag else 0], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def gather_objects(obj):
    if not active():
        return [obj]
    out = [None] * world()
    dist.all_gather_object(out, obj)
    return out


class ShardSampler(torch.utils.data.Sampler):
    """Deterministic, non-padded shard of range(n) for this rank (evaluation: every item exactly once)."""

    def __init__(self, n: int, rank_: int | None = None, world_: int | None = None):
        self.idx = list(range(n))[(rank() if rank_ is None else rank_)::(world() if world_ is None else world_)]

    def __iter__(self):
        return iter(self.idx)

    def __len__(self):
        return len(self.idx)


def wanted(setting, n_gpus: int) -> int:
    """How many processes to launch: B.ddp 'auto' -> all visible GPUs; False/1 -> 1; int -> min(int, GPUs)."""
    if setting in (False, None, 0, 1, 'off'):
        return 1
    if setting in (True, 'auto'):
        return n_gpus
    return max(1, min(int(setting), n_gpus))


def launch(cfg: dict, env, nproc: int, job_dir: str) -> int:
    """Run training in ``nproc`` processes via torchrun; returns the exit code (streams the output)."""
    import dataclasses
    import subprocess
    os.makedirs(job_dir, exist_ok=True)
    job = os.path.join(job_dir, 'ddp_job.json')
    json.dump({'cfg': cfg, 'env': dataclasses.asdict(env)}, open(job, 'w'))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    penv = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get('PYTHONPATH', ''),
                OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '1'))
    # rank 0 alone writes 3.8 GB checkpoints while rank 1 waits in the next collective; give the
    # NCCL heartbeat monitor room so a slow disk is not mistaken for a hang (default 480 s)
    penv.setdefault('TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC', '3600')
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={nproc}',
           '-m', 'nes2net.ddp', job]
    p = subprocess.Popen(cmd, env=penv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:                      # stream so notebook cells / logs show progress
        print(line, end='', flush=True)
    return p.wait()


def _worker(job_path: str):
    from .env import Env
    from . import run
    job = json.load(open(job_path))
    local = int(os.environ.get('LOCAL_RANK', 0))
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local)
    # long timeout: rank 0 alone pulls the run, loads the data and builds the dev-aug cache first
    kw = {'device_id': torch.device('cuda', local)} if cuda else {}
    dist.init_process_group('nccl' if cuda else 'gloo', timeout=timedelta(hours=3), **kw)
    e = job['env']
    env = Env(e['platform'], e['work'], e['tmp'], max(1, e['workers'] // world()),
              f'cuda:{local}' if cuda else 'cpu')
    try:
        run.train(job['cfg'], env)
    finally:
        barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    _worker(sys.argv[1])
