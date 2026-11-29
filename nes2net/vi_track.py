"""Vietnamese track (report/VI_PLAN.md), reduced version: P0 zero-shot + P1 fine-tune on VSASV with variants
V0 (author's recipe), V1 (+ exact BatchNorm recalibration), V2 (+ multi-source bona fide), 2 seeds each,
initialised from the RELEASED Nes2Net-X checkpoint. Every run is also scored on the FLEURS/VIVOS TTS probe (P3,
cross-source) and on an ITW subset (forgetting of English).

    python -m nes2net.vi_track --work W build                 # VSASV speaker-disjoint subset -> W/vsasv + HF
    python -m nes2net.vi_track --work W run --variant V0 --seed 0
    python -m nes2net.vi_track --work W run --variant P0       # zero-shot released ckpt (no training)

Results: W/vi_track/<variant>_s<seed>.json, mirrored to HF runB3_vitrack/.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import logging
import os
import time

import numpy as np
import soundfile as sf
import torch

from .data import Item

log = logging.getLogger('nes2net.vi_track')
REPO = 'trinhphamtrunghieu/nes2net-runs'
VSASV = 'hustep-lab/VSASV-Dataset'
# per split and utt_type: how many utterances (replay: everything, it is tiny)
SIZES = {'train': {'bonafide': 6000, 'voice_conversion': 3000, 'adversarial_attack': 3000, 'replay': 10**9},
         'dev': {'bonafide': 800, 'voice_conversion': 400, 'adversarial_attack': 400, 'replay': 10**9},
         'test': {'bonafide': 3000, 'voice_conversion': 1500, 'adversarial_attack': 1500, 'replay': 10**9}}
VARIANTS = {
    'V0': {'bn_recal_batches': 0, 'multi_bona': False},     # author's fine-tuning pipeline
    'V1': {'bn_recal_batches': 200, 'multi_bona': False},   # + exact BatchNorm recalibration (our change)
    'V2': {'bn_recal_batches': 200, 'multi_bona': True},    # + bona fide from FLEURS and VIVOS train
    'V0b': {'bn_recal_batches': 0, 'multi_bona': False, 'freeze_ssl': True},  # back-end-only (XLS-R frozen)
}


def wise_state(ft_sd, orig_sd, alpha):
    """WiSE-FT: alpha * fine-tuned + (1 - alpha) * original for float tensors; integer buffers from fine-tuned."""
    out = {}
    for k, v in ft_sd.items():
        o = orig_sd[k]
        out[k] = (alpha * v.float() + (1 - alpha) * o.float()).to(v.dtype) if v.is_floating_point() else v.clone()
    return out


def split_of(speaker: str) -> str:
    """Speaker-disjoint 70/10/20 split, stable across machines."""
    h = int(hashlib.md5(speaker.encode()).hexdigest(), 16) % 100
    return 'train' if h < 70 else ('dev' if h < 80 else 'test')


def build(work: str, seed: int = 0, upload: bool = True):
    """Census of (utt_type, speaker) over all shards, then sample SIZES per split/type, reading as few shards as
    possible, and store 16 kHz FLAC + manifest.json under work/vsasv (and on the HF run repo)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    files = sorted(fs.glob(f'datasets/{VSASV}/data/*.parquet'))
    rows = []                                      # (file, row, utt_type, speaker)
    for f in files:
        t = pq.read_table(fs.open(f), columns=['utt_type', 'label'])
        rows += [(f, i, u, s) for i, (u, s) in enumerate(zip(t['utt_type'].to_pylist(), t['label'].to_pylist()))]
    log.info('VSASV census: %d rows in %d shards', len(rows), len(files))
    rng = np.random.default_rng(seed)
    want = {}                                      # file -> {row: (split, type)}
    plan = {}
    for split, sizes in SIZES.items():
        for typ, n in sizes.items():
            cand = [r for r in rows if r[2] == typ and split_of(str(r[3])) == split]
            if not cand:
                continue
            # prefer few shards: shuffle shards, take rows shard by shard until n
            shards = sorted({r[0] for r in cand}); rng.shuffle(shards)
            by = {}
            for r in cand:
                by.setdefault(r[0], []).append(r)
            got = []
            for sh in shards:
                got += by[sh]
                if len(got) >= n:
                    break
            got = [got[i] for i in rng.permutation(len(got))[:n]]
            plan[f'{split}/{typ}'] = {'n': len(got), 'shards': len({r[0] for r in got}),
                                      'speakers': len({r[3] for r in got})}
            for r in got:
                want.setdefault(r[0], {})[r[1]] = (split, typ, str(r[3]))
    log.info('VSASV plan: %s', plan)
    out = os.path.join(work, 'vsasv'); manifest = []
    for k, (f, sel) in enumerate(sorted(want.items())):
        tb = pq.read_table(fs.open(f), columns=['file', 'audio']).take(sorted(sel)).to_pylist()
        for ri, r in zip(sorted(sel), tb):
            split, typ, spk = sel[ri]
            x = np.asarray(r['audio']['array'], np.float32)
            if r['audio']['sampling_rate'] != 16000:
                import librosa; x = librosa.resample(x, orig_sr=r['audio']['sampling_rate'], target_sr=16000)
            key = f'vsasv_{typ}_{r["file"].replace("/", "_").rsplit(".", 1)[0]}'
            p = os.path.join(out, split, f'{key}.flac'); os.makedirs(os.path.dirname(p), exist_ok=True)
            sf.write(p, x, 16000, format='FLAC')
            manifest.append({'key': key, 'split': split, 'type': typ, 'speaker': spk,
                             'label': 1 if typ == 'bonafide' else 0, 'path': os.path.relpath(p, out)})
        if (k + 1) % 10 == 0:
            log.info('VSASV: %d/%d shards read', k + 1, len(want))
    json.dump({'plan': plan, 'items': manifest}, open(os.path.join(out, 'manifest.json'), 'w'))
    if upload:
        import tarfile
        from huggingface_hub import HfApi
        tp = os.path.join(work, 'vsasv_subset.tar')
        with tarfile.open(tp, 'w') as tf:
            tf.add(out, arcname='vsasv')
        HfApi().upload_file(path_or_fileobj=tp, path_in_repo='vsasv_subset/vsasv_subset.tar', repo_id=REPO,
                            commit_message='VSASV speaker-disjoint subset (cc-by-nc-4.0, private)')
    return plan


def load_vsasv(work: str):
    out = os.path.join(work, 'vsasv')
    if not os.path.exists(os.path.join(out, 'manifest.json')):
        import tarfile
        from huggingface_hub import hf_hub_download
        tp = hf_hub_download(REPO, 'vsasv_subset/vsasv_subset.tar', local_dir=work)
        with tarfile.open(tp) as tf:
            tf.extractall(work)
    m = json.load(open(os.path.join(out, 'manifest.json')))
    sets = {'train': [], 'dev': [], 'test': []}
    for r in m['items']:
        sets[r['split']].append(Item(r['key'], os.path.join(out, r['path']), r['label'],
                                     {'attack': '-' if r['label'] else r['type'], 'speaker': r['speaker']}))
    return sets


def extra_bona(work: str, n_fleurs=None, n_vivos=3000):
    """Bona fide from FLEURS vi train and VIVOS train (other microphones/speakers) for V2."""
    from .tts_probe import load_fleurs, _wav_bytes
    items = [Item(f'fleurs_tr_{r["id"]}', _wav_bytes(r['audio']), 1, {'attack': '-', 'src': 'fleurs'})
             for r in load_fleurs('vi_vn', 'train', n_fleurs, os.path.join(work, '_fleurs'))]
    try:
        from datasets import Audio, load_dataset
        from .vi_bench import _to16k
        ds = load_dataset('AILAB-VNUHCM/vivos', split='train', revision='refs/convert/parquet')
        ds = ds.cast_column('audio', Audio(decode=False))
        for i, r in enumerate(ds):
            if i >= n_vivos:
                break
            x = _to16k(r['audio']['bytes'] if r['audio'].get('bytes') else r['audio']['path'])
            items.append(Item(f'vivos_tr_{i}', _wav_bytes(x), 1, {'attack': '-', 'src': 'vivos'}))
    except Exception as e:
        log.warning('VIVOS train unavailable: %r', e)
    return items


def tts_probe_items(work: str):
    """P3: FLEURS test bona + VIVOS test bona vs the TTS systems synthesised by vi_bench (if cached on this box)."""
    from .vi_bench import load_vivos_test, make_items, synthesize, SYSTEMS
    from .tts_probe import load_fleurs
    test = load_fleurs('vi_vn', 'test', None, os.path.join(work, '_fleurs'))
    cache = os.path.join(work, 'vi_bench', 'tts', 'test')
    sp = {s: synthesize(s, test, cache, 'cuda') for s in SYSTEMS if s != 'vixtts'}
    sp = {k: v for k, v in sp.items() if v}
    sets = {'tts_fleurs_bona': make_items(test, sp)}
    viv = load_vivos_test(limit=1000)
    if viv:
        sets['tts_vivos_bona'] = make_items(viv, sp, bona_tag='vivos')
    return sets


def evaluate(model, sets, device, workers):
    from . import engine
    from .vi_bench import summarize
    return {name: summarize(engine.score(model, items, bs=32, device=device, workers=workers, desc=name), items)
            for name, items in sets.items()}


def main(argv=None):
    from . import engine
    from .datasets_zoo import get_items
    from .model import load_official_checkpoint
    from huggingface_hub import HfApi, hf_hub_download
    p = argparse.ArgumentParser()
    p.add_argument('--work', required=True)
    p.add_argument('cmd', choices=['build', 'run'])
    p.add_argument('--variant', default='P0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--itw_n', type=int, default=2000)
    p.add_argument('--export_weights', action='store_true', help='upload fp16 weights (fine-tuned + WiSE) to HF demo_weights/')
    p.add_argument('--skip_eval', action='store_true', help='train/export only: no probe synthesis, no scoring, no json')
    p.add_argument('--wise', default='', help='comma-separated WiSE-FT alphas scored after fine-tuning, e.g. 0.25,0.5')
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s | %(message)s')
    if a.cmd == 'build':
        print(build(a.work)); return
    dev = 'cuda'; workers = min(8, os.cpu_count() or 2)
    root = os.path.join(a.work, 'vi_track'); os.makedirs(root, exist_ok=True)
    tag = a.variant if a.variant == 'P0' else (a.variant + ('' if a.epochs == 3 else f'_e{a.epochs}')
                                               + ('' if a.lr == 1e-6 else f'_lr{a.lr:g}') + f'_s{a.seed}')
    rp = os.path.join(root, f'{tag}.json')
    vs = load_vsasv(a.work)
    sets = {'vsasv_test': vs['test']}
    if not a.skip_eval:
        sets.update(tts_probe_items(a.work))
        sets['itw_subset'] = get_items(f'hfbench:InTheWild@{a.itw_n}')
    ck = hf_hub_download('SpeechAntiSpoofingBenchmarks/Nes2Net', 'nes2net_x_DF1.65.pth')
    res = {'variant': a.variant, 'seed': a.seed, 'init': 'released nes2net_x_DF1.65.pth',
           'n': {k: len(v) for k, v in {**vs, **sets}.items()}}
    if a.variant == 'P0':
        m = load_official_checkpoint(ck).to(dev)
    else:
        cfg = VARIANTS[a.variant]
        train = list(vs['train']) + (extra_bona(a.work) if cfg['multi_bona'] else [])
        res.update(cfg=cfg, epochs=a.epochs, lr=a.lr, n_train=len(train), n_train_bona=sum(i.label for i in train))
        engine.set_seed(a.seed)
        frz = cfg.get('freeze_ssl', False)
        m = load_official_checkpoint(ck, gradient_checkpointing=not frz, freeze_ssl=frz)
        out = os.path.join(root, f'ft_{tag}')
        t0 = time.time()
        hist = engine.train(m, train, vs['dev'], out, epochs=a.epochs, lr=a.lr, bs=12, algo=4, val_aug=False,
                            device=dev, amp=True, workers=workers, resume=False, keep_best_k=1, log_every=100,
                            eval_bs=48, bn_recal_batches=cfg['bn_recal_batches'])
        res['history'] = hist; res['train_min'] = round((time.time() - t0) / 60, 1)
        best = os.path.join(out, 'best_eer.pth')         # model selection on the VSASV dev split
        m.load_state_dict(torch.load(best, map_location='cpu'))
        m.to(dev)
    if not a.skip_eval:
        res['eval'] = evaluate(m, sets, dev, workers)
        _save(res, root, tag)
    if a.export_weights and a.variant != 'P0':
        _export(m.state_dict(), root, tag)
    if a.wise and a.variant != 'P0':
        ft_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        orig_sd = load_official_checkpoint(ck).state_dict()
        for al in [float(x) for x in a.wise.split(',') if x]:
            m.load_state_dict(wise_state(ft_sd, orig_sd, al)); m.to(dev)
            if a.export_weights:
                _export(m.state_dict(), root, f'{tag}_wise{al:g}')
            if not a.skip_eval:
                r2 = {k: v for k, v in res.items() if k != 'history'}
                r2.update(variant=f'{a.variant}+wise', wise_alpha=al, eval=evaluate(m, sets, dev, workers))
                _save(r2, root, f'{tag}_wise{al:g}')


def _export(sd, root, tag):
    """fp16 state_dict of SSLNes2Net (load with SSLNes2Net(pretrained_ssl=False).load_state_dict) -> HF demo_weights/."""
    from huggingface_hub import HfApi
    p = os.path.join(root, f'{tag}.fp16.pth')
    torch.save({k: (v.half() if v.is_floating_point() else v).cpu() for k, v in sd.items()}, p)
    HfApi().upload_file(path_or_fileobj=p, path_in_repo=f'demo_weights/{tag}.fp16.pth', repo_id=REPO,
                        commit_message=f'demo weights {tag}')
    log.info('exported %s', p)


def _save(res, root, tag):
    from huggingface_hub import HfApi
    rp = os.path.join(root, f'{tag}.json')
    json.dump(res, open(rp, 'w'), indent=1)
    log.info('%s: %s', tag, {k: v.get('pooled_all', {}).get('eer') for k, v in res['eval'].items()})
    try:
        HfApi().upload_file(path_or_fileobj=rp, path_in_repo=f'runB3_vitrack/{tag}.json', repo_id=REPO,
                            commit_message=f'vi_track {tag}')
    except Exception as e:
        log.warning('upload failed: %r', e)


if __name__ == '__main__':
    main()
