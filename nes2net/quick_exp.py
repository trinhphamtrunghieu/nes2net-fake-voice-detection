"""Two quick diagnostics (29/11 evening, report/CHANGELOG.md):

  cont  - continue training the RELEASED Nes2Net-X checkpoint on full ASVspoof2019 LA train with OUR pipeline
          (paper recipe: lr 2.5e-7, bs 12, RawBoost 4, weighted CE, 4 s crops, AMP, Precise-BN 200) for N epochs
          and score an ITW subset (4 s) before and after every epoch. A good model that degrades on ITW after one
          epoch => our training loop damages generalisation; stable => the gap comes from elsewhere (init/recipe).
  crops - long-utterance scoring on an ITW subset for the released checkpoint and runB3: first 4 s, full
          utterance, old multicrop (tiled remainder) and overlapping 4 s windows (hop 2 s, last window aligned
          to the end, no tiling), by duration bucket.

    python -m nes2net.quick_exp --work W cont --epochs 2 --itw_n 4000
    python -m nes2net.quick_exp --work W crops --n 3000
Results: W/quick_exp/<cmd>.json, mirrored to HF runB3_quick/<cmd>.json.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os

import numpy as np
import torch

log = logging.getLogger('nes2net.quick_exp')
REPO = 'trinhphamtrunghieu/nes2net-runs'
WIN = 64600


def _upload(path, name):
    try:
        from huggingface_hub import HfApi
        HfApi().upload_file(path_or_fileobj=path, path_in_repo=f'runB3_quick/{name}', repo_id=REPO,
                            commit_message=f'quick_exp {name}')
    except Exception as e:
        log.warning('upload failed: %r', e)


def overlap_windows(x, win=WIN, hop=WIN // 2, max_windows=16):
    """4 s windows with 2 s hop; the last window ends at the end of x; x shorter than win is padded like
    training (tiled) because the model never saw shorter inputs."""
    from .data import pad
    if len(x) <= win:
        return [pad(x, win)]
    starts = list(range(0, len(x) - win + 1, hop))
    if starts[-1] != len(x) - win:
        starts.append(len(x) - win)
    if len(starts) > max_windows:                     # evenly subsample very long files
        starts = [starts[int(i)] for i in np.linspace(0, len(starts) - 1, max_windows)]
    return [x[s:s + win] for s in starts]


@torch.no_grad()
def overlap_scores(model, items, device, bs=16):
    from .data import WaveDataset
    ds = WaveDataset(items, full=True)
    model.eval(); out = {}
    for i in range(len(ds)):
        x, _, k = ds[i]
        segs = overlap_windows(x.numpy())
        s = []
        for j in range(0, len(segs), bs):
            xb = torch.from_numpy(np.stack(segs[j:j + bs])).to(device)
            with torch.autocast('cuda', dtype=torch.float16, enabled=device.startswith('cuda')):
                s.append(model(xb)[:, 1].float().cpu())
        out[k] = float(torch.cat(s).mean())
    return out


def main(argv=None):
    from huggingface_hub import hf_hub_download
    from . import engine
    from .data import balanced_subset
    from .datasets_zoo import get_items
    from .itw_diag import _eer, _load, multicrop_scores
    from .model import load_official_checkpoint
    p = argparse.ArgumentParser()
    p.add_argument('--work', required=True)
    p.add_argument('cmd', choices=['cont', 'crops', 'shortcut'])
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--itw_n', type=int, default=4000)
    p.add_argument('--n', type=int, default=3000)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s | %(message)s')
    dev = 'cuda'; workers = min(8, os.cpu_count() or 2)
    root = os.path.join(a.work, 'quick_exp'); os.makedirs(root, exist_ok=True)
    rp = os.path.join(root, f'{a.cmd}.json'); R = {}
    save = lambda: (json.dump(R, open(rp, 'w'), indent=1), _upload(rp, f'{a.cmd}.json'))
    ck = hf_hub_download('SpeechAntiSpoofingBenchmarks/Nes2Net', 'nes2net_x_DF1.65.pth')

    if a.cmd == 'shortcut':
        # Does a TTS-mixed fine-tune (vi_track2 V3) separate TTS from bona fide, or FLEURS recordings from the rest?
        # Score bona fide from OTHER sources (VIVOS test, VSASV test, ITW) against the same Vietnamese TTS spoofs.
        from .model import SSLNes2Net
        from .vi_bench import load_vivos_test, make_items
        from .vi_track import load_vsasv
        from .vi_track2 import load_tts, log_odds, eer_of
        tts = load_tts(a.work)
        vi_spoof = [it for it in tts['vi_test'] if it.label == 0]
        fl_bona = [it for it in tts['vi_test'] if it.label == 1]
        viv = make_items(load_vivos_test(limit=1000), {}, bona_tag='vivos')
        vs = load_vsasv(a.work)['test']
        itw = get_items('hfbench:InTheWild@2000')
        tok = os.environ.get('HF_TOKEN')
        def ft(f):
            m = SSLNes2Net(pretrained_ssl=False)
            sd = torch.load(hf_hub_download(REPO, f, token=tok), map_location='cpu')
            m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}); return m
        models = {'released': lambda: load_official_checkpoint(ck), 'V0_s2': lambda: ft('demo_weights/V0_s2.fp16.pth'),
                  'V3_s0_a1': lambda: ft('demo_weights/V3_s0_a1.fp16.pth')}
        for mname, mk in models.items():
            m = mk().to(dev)
            sc = {}
            for its in (vi_spoof, fl_bona, viv, vs, itw):
                sc.update(log_odds(m, its, dev, workers))
            mean = lambda its: round(float(np.mean([sc[i.key] for i in its])), 3)
            R[mname] = {'eer_fleurs_bona_vs_vi_tts': eer_of(sc, fl_bona + vi_spoof),
                        'eer_vivos_bona_vs_vi_tts': eer_of(sc, viv + vi_spoof),
                        'eer_vsasv_bona_vs_vi_tts': eer_of(sc, [i for i in vs if i.label == 1] + vi_spoof),
                        'eer_itw': eer_of(sc, itw),
                        'mean_log_odds': {'vi_tts_spoof': mean(vi_spoof), 'fleurs_bona': mean(fl_bona), 'vivos_bona': mean(viv),
                                          'vsasv_bona': mean([i for i in vs if i.label == 1]),
                                          'itw_bona': mean([i for i in itw if i.label == 1]),
                                          'itw_spoof': mean([i for i in itw if i.label == 0])}}
            log.info('%s: %s', mname, R[mname]); save()
            del m; torch.cuda.empty_cache()
    elif a.cmd == 'cont':
        itw = get_items(f'hfbench:InTheWild@{a.itw_n}')
        tr, dv = get_items('asv19:train'), get_items('asv19:validation@6000')
        itw4s = lambda m: _eer(engine.score(m, itw, bs=48, device=dev, workers=workers, desc='ITW 4s'), itw)
        m = load_official_checkpoint(ck, gradient_checkpointing=True).to(dev)
        R.update(recipe={'lr': 2.5e-7, 'bs': 12, 'algo': 4, 'bn_recal_batches': 200, 'amp': True},
                 n_train=len(tr), n_itw=len(itw), itw4s_by_epoch={'0 (released)': itw4s(m)})
        log.info('released: ITW 4s %.2f', R['itw4s_by_epoch']['0 (released)']); save()
        engine.set_seed(0)
        for ep in range(1, a.epochs + 1):
            hist = engine.train(m, tr, dv, os.path.join(root, f'cont_ep{ep}'), epochs=1, lr=2.5e-7, bs=12, algo=4,
                                device=dev, amp=True, workers=workers, resume=False, keep_best_k=1, log_every=200,
                                eval_bs=48, bn_recal_batches=200)
            R['itw4s_by_epoch'][str(ep)] = itw4s(m)
            R.setdefault('history', []).append(hist[-1] if isinstance(hist, list) and hist else hist)
            log.info('after epoch %d: ITW 4s %.2f', ep, R['itw4s_by_epoch'][str(ep)]); save()
    else:
        import soundfile as sf
        itw = get_items('hfbench:InTheWild')
        sub = balanced_subset(itw, a.n, seed=0, bona_frac=0.5)          # same subset as itw_diag D3
        dur = {}
        for it in sub:
            src = it.source.read() if hasattr(it.source, 'read') else it.source
            info = sf.info(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
            dur[it.key] = info.frames / info.samplerate
        buckets = [('<4s', 0, 4), ('4-8s', 4, 8), ('8-16s', 8, 16), ('>=16s', 16, 1e9)]
        R['n'] = len(sub)
        tok = os.environ.get('HF_TOKEN')
        models = {'released': lambda: load_official_checkpoint(ck),
                  'runB3_last_state': lambda: _load(hf_hub_download(REPO, 'runB3/last_state.pth', token=tok))}
        for mname, mk in models.items():
            m = mk().to(dev); r = {}
            sc = {'first4s': engine.score(m, sub, bs=48, device=dev, workers=workers, desc='first 4 s'),
                  'full_utt': engine.score(m, sub, bs=1, device=dev, workers=workers, full=True, desc='full utt'),
                  'multicrop_tiled': multicrop_scores(m, sub, dev),
                  'overlap_4s_hop2s': overlap_scores(m, sub, dev)}
            for how, s in sc.items():
                r[how] = {'all': _eer(s, sub)}
                for bn, lo, hi in buckets:
                    part = [it for it in sub if lo <= dur[it.key] < hi]
                    if {it.label for it in part} == {0, 1}:
                        r[how][bn] = {'eer': _eer(s, part), 'n': len(part)}
            R[mname] = r; log.info('%s: %s', mname, {k: v['all'] for k, v in r.items()}); save()
            del m; torch.cuda.empty_cache()
    log.info('quick_exp %s done -> %s', a.cmd, rp)


if __name__ == '__main__':
    main()
