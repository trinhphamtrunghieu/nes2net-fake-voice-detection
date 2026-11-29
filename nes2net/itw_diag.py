"""Why is In-the-Wild (ITW) bad for runB3, and worse on full utterances than on 4 s crops?

D1  checkpoint trajectory: ITW 4 s EER of runB2 epoch 22 and runB3 epochs 38/41/42/47, best_eer, avg
D2  BatchNorm statistics on fixed weights (runB3 last_state = epoch 50, its stats evolved with momentum 0.1
    like the official code; and avg.pth): as saved | recalibrated on clean LA19 train | recalibrated on
    RawBoost LA19 train (what training did) | recalibrated on unlabeled ITW audio (AdaBN, diagnostic only:
    transductive, never a reportable result)
D3  long utterances, on a balanced ITW subset: first 4 s vs whole utterance vs mean score over 4 s windows,
    EER per duration bucket

    python -m nes2net.itw_diag --work WORK          -> WORK/itw_diag/results.json
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os

import numpy as np
import torch

log = logging.getLogger('nes2net.itw_diag')
REPO = 'trinhphamtrunghieu/nes2net-runs'


def _load(path):
    from .model import SSLNes2Net
    sd = torch.load(path, map_location='cpu', weights_only=False)
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    m = SSLNes2Net(pretrained_ssl=False); m.load_state_dict(sd)
    return m


def _eer(scores, items):
    from .engine import evaluate_scores
    return round(evaluate_scores(scores, items, by_attack=False)['eer'], 3)


@torch.no_grad()
def multicrop_scores(model, items, device, win=64600, max_windows=16, bs=16):
    """Mean bona-fide logit over consecutive 4 s windows (last window tiled like training's pad)."""
    from .data import WaveDataset, pad
    ds = WaveDataset(items, full=True)
    model.eval(); out = {}
    for i in range(len(ds)):
        x, _, k = ds[i]; x = x.numpy()
        n = max(1, int(np.ceil(len(x) / win)))
        segs = [pad(x[j * win:(j + 1) * win], win) for j in range(min(n, max_windows))]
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
    from .datasets_zoo import get_items
    from .data import balanced_subset
    p = argparse.ArgumentParser()
    p.add_argument('--work', required=True)
    p.add_argument('--n_long', type=int, default=3000)
    p.add_argument('--parts', default='d1,d2,d3')
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s | %(message)s')
    dev = 'cuda'; workers = min(8, os.cpu_count() or 2)
    root = os.path.join(a.work, 'itw_diag'); os.makedirs(root, exist_ok=True)
    rp = os.path.join(root, 'results.json')
    R = json.load(open(rp)) if os.path.exists(rp) else {}
    save = lambda: json.dump(R, open(rp, 'w'), indent=1)
    tok = os.environ.get('HF_TOKEN')
    ck = lambda f: hf_hub_download(REPO, f, token=tok, local_dir=os.path.join(a.work, '_ck'))
    itw = get_items('hfbench:InTheWild')
    la_train = get_items('asv19:train')
    R['n_itw'] = len(itw); save()

    def itw4s(m):
        return _eer(engine.score(m, itw, bs=48, device=dev, workers=workers, desc='ITW 4s'), itw)

    if 'd1' in a.parts:
        D1 = R.setdefault('d1_itw4s_by_checkpoint', {})
        cks = {'runB2_ep22': 'runB2/best_eer.pth', 'runB3_ep38': 'runB3/epoch_38.pth', 'runB3_ep41': 'runB3/epoch_41.pth',
               'runB3_ep42': 'runB3/epoch_42.pth', 'runB3_ep47': 'runB3/epoch_47.pth', 'runB3_best_eer': 'runB3/best_eer.pth'}
        for name, f in cks.items():
            if name in D1:
                continue
            try:
                m = _load(ck(f)).to(dev)
            except Exception as e:
                D1[name] = {'error': repr(e)}; save(); continue
            D1[name] = itw4s(m); log.info('D1 %s: ITW 4s EER %.2f%%', name, D1[name]); save()
            del m; torch.cuda.empty_cache()
        avg = os.path.join(a.work, 'runB3', 'avg.pth')
        if os.path.exists(avg) and 'runB3_avg' not in D1:
            m = _load(avg).to(dev); D1['runB3_avg'] = itw4s(m); save(); del m

    variants = {'as_saved': None, 'recal_clean_LA19': ('la', 0), 'recal_rawboost_LA19': ('la', 4),
                'adabn_ITW_unlabeled_DIAGNOSTIC': ('itw', 0)}
    if 'd2' in a.parts:
        D2 = R.setdefault('d2_bn_variants_itw4s', {})
        bases = {'runB3_last_state_ep50': ck('runB3/last_state.pth')}
        avg = os.path.join(a.work, 'runB3', 'avg.pth')
        if os.path.exists(avg):
            bases['runB3_avg'] = avg
        for bname, path in bases.items():
            base = _load(path)
            for vname, how in variants.items():
                key = f'{bname} | {vname}'
                if key in D2:
                    continue
                m = copy.deepcopy(base).to(dev)
                if how:
                    src, algo = how
                    engine.recalibrate_bn(m, la_train if src == 'la' else itw, 200, 12, algo=algo, seed=0,
                                          device=dev, workers=workers)
                D2[key] = itw4s(m); log.info('D2 %s: ITW 4s EER %.2f%%', key, D2[key]); save()
                del m; torch.cuda.empty_cache()
            del base

    if 'd3' in a.parts:
        D3 = R.setdefault('d3_long_utterances', {})
        sub = balanced_subset(itw, a.n_long, seed=0, bona_frac=0.5)
        import io, soundfile as sf
        dur = {}
        for it in sub:
            src = it.source.read() if hasattr(it.source, 'read') else it.source
            info = sf.info(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
            dur[it.key] = info.frames / info.samplerate
        buckets = [('<4s', 0, 4), ('4-8s', 4, 8), ('8-16s', 8, 16), ('>=16s', 16, 1e9)]
        D3['n'] = len(sub)
        D3['duration_s'] = {'mean': round(float(np.mean(list(dur.values()))), 2),
                            'bona_mean': round(float(np.mean([dur[it.key] for it in sub if it.label == 1])), 2),
                            'spoof_mean': round(float(np.mean([dur[it.key] for it in sub if it.label == 0])), 2)}
        models = {'runB3_avg': os.path.join(a.work, 'runB3', 'avg.pth'),
                  'runB3_last_state_ep50': ck('runB3/last_state.pth')}
        for mname, path in models.items():
            if not os.path.exists(path) or mname in D3:
                continue
            m = _load(path).to(dev); r = {}
            sc = {'first4s': engine.score(m, sub, bs=48, device=dev, workers=workers, desc='first 4 s'),
                  'full_utt': engine.score(m, sub, bs=1, device=dev, workers=workers, full=True, desc='full utt'),
                  'multicrop_mean': multicrop_scores(m, sub, dev)}
            for how, s in sc.items():
                r[how] = {'all': _eer(s, sub)}
                for bn, lo, hi in buckets:
                    part = [it for it in sub if lo <= dur[it.key] < hi]
                    if {it.label for it in part} == {0, 1}:
                        r[how][bn] = {'eer': _eer(s, part), 'n': len(part)}
            D3[mname] = r; log.info('D3 %s: %s', mname, {k: v['all'] for k, v in r.items()}); save()
            del m; torch.cuda.empty_cache()
    log.info('itw_diag done -> %s', rp)


if __name__ == '__main__':
    main()
