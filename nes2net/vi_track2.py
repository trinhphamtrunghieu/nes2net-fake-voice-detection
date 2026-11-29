"""Vietnamese track, round 2 (29/11 night, report/FINDINGS.md section 7): attack the TTS forgetting.

All runs start from the RELEASED Nes2Net-X checkpoint, fine-tune 3 epochs on the VSASV speaker-disjoint subset
(vi_track build) and are scored for several WiSE-FT alphas (alpha * fine-tuned + (1 - alpha) * released). The alpha
and a decision threshold are chosen on the DEV split only (VSASV dev + TTS dev); test numbers are then reported.

Variants (train data / training changes):
  V0      VSASV only (baseline of round 1, re-run under the new evaluation)
  V3      + TTS spoofs: FLEURS-vi train sentences by mms and edge_f, with the FLEURS-vi train recordings as bona fide
  V4      V3 + codec augmentation (half of the training files re-encoded as MP3 / Opus / Vorbis at random quality)
  V5      V3 + XLS-R CNN and transformer layers 0-11 frozen (only layers 12-23 and the back-end adapt)
  V6      V3 + rehearsal: 3000 ASVspoof 2019 LA train files
  V3noVC  P2: V3 without voice conversion in train (VC is unseen at test)
  V3noADV P2: V3 without adversarial attacks in train
  V0c     debug of round-1 V0b: XLS-R frozen AND back-end BatchNorm kept in eval mode, lr 1e-4

Test sets: vsasv_test; tts_vi (FLEURS-vi test bona vs mms, edge_f [seen] and gtts, edge_m [unseen]);
tts_en (FLEURS-en test bona vs gtts_en, edge_en, all unseen: the demo failure case); itw_subset (English forgetting).

    python -m nes2net.vi_track2 --work W build_tts          # once: synthesise + upload vi_tts2/tts2.tar
    python -m nes2net.vi_track2 --work W run --variant V3 --seed 0 [--export]
Results: W/vi_track2/<variant>_s<seed>.json -> HF runB3_vitrack2/.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import tarfile
import time

import numpy as np
import soundfile as sf
import torch

from .data import Item

log = logging.getLogger('nes2net.vi_track2')
REPO = 'trinhphamtrunghieu/nes2net-runs'
TAR = 'vi_tts2/tts2.tar'
ALPHAS = (0.5, 0.6, 0.75, 0.9, 1.0)
SEEN_VI, UNSEEN_VI, UNSEEN_EN = ('mms', 'edge_f'), ('gtts', 'edge_m'), ('gtts_en', 'edge_en')
N_TR, N_DV, N_EN = 1500, 300, 300
VARIANTS = {
    'V0': {}, 'V3': {'tts': True}, 'V4': {'tts': True, 'codec': True}, 'V5': {'tts': True, 'freeze_layers': 12},
    'V6': {'tts': True, 'rehearsal': 3000}, 'V3noVC': {'tts': True, 'drop': 'voice_conversion'},
    'V3noADV': {'tts': True, 'drop': 'adversarial_attack'},
    'V0c': {'freeze_ssl': True, 'bn_eval': True, 'lr': 1e-4},
}


# ------------------------------------------------------------------------------------------- TTS data
def build_tts(work):
    """Synthesise every TTS set once and upload it as one tar (other boxes download it)."""
    from .tts_probe import load_fleurs
    from .vi_bench import synthesize
    root = os.path.join(work, 'tts2'); os.makedirs(root, exist_ok=True)
    rows = {'vi_train': load_fleurs('vi_vn', 'train', N_TR, os.path.join(work, '_fleurs')),
            'vi_dev': load_fleurs('vi_vn', 'validation', N_DV, os.path.join(work, '_fleurs')),
            'vi_test': load_fleurs('vi_vn', 'test', None, os.path.join(work, '_fleurs')),
            'en_test': load_fleurs('en_us', 'test', N_EN, os.path.join(work, '_fleurs'))}
    systems = {'vi_train': SEEN_VI, 'vi_dev': SEEN_VI, 'vi_test': SEEN_VI + UNSEEN_VI, 'en_test': UNSEEN_EN}
    man = {}
    for split, rs in rows.items():
        d = os.path.join(root, split); os.makedirs(os.path.join(d, 'bona'), exist_ok=True)
        for r in rs:
            sf.write(os.path.join(d, 'bona', f'{r["id"]}.flac'), r['audio'], 16000, format='FLAC')
        man[split] = {'bona': [r['id'] for r in rs], 'spoof': {}}
        for s in systems[split]:
            paths = synthesize(s, rs, d, 'cuda')
            man[split]['spoof'][s] = sorted(paths)
            log.info('%s / %s: %d of %d', split, s, len(paths), len(rs))
    json.dump(man, open(os.path.join(root, 'manifest.json'), 'w'))
    tp = os.path.join(work, 'tts2.tar')
    with tarfile.open(tp, 'w') as tf:
        tf.add(root, arcname='tts2')
    from huggingface_hub import HfApi
    HfApi().upload_file(path_or_fileobj=tp, path_in_repo=TAR, repo_id=REPO, commit_message='vi_track2 TTS sets')
    return {k: {'bona': len(v['bona']), **{s: len(p) for s, p in v['spoof'].items()}} for k, v in man.items()}


def load_tts(work):
    root = os.path.join(work, 'tts2')
    if not os.path.exists(os.path.join(root, 'manifest.json')):
        from huggingface_hub import hf_hub_download
        with tarfile.open(hf_hub_download(REPO, TAR, local_dir=work)) as tf:
            tf.extractall(work)
    man = json.load(open(os.path.join(root, 'manifest.json')))
    out = {}
    for split, m in man.items():
        d = os.path.join(root, split)
        its = [Item(f'{split}_bona_{i}', os.path.join(d, 'bona', f'{i}.flac'), 1, {'attack': '-'}) for i in m['bona']]
        for s, ids in m['spoof'].items():
            its += [Item(f'{split}_{s}_{i}', os.path.join(d, s, f'{i}.flac'), 0, {'attack': s}) for i in ids]
        out[split] = its
    return out


# ------------------------------------------------------------------------------------------- training changes
def codec_augment(items, seed, frac=0.5):
    """Replace `frac` of the files by an MP3 / Opus / Vorbis round trip at random quality (in memory)."""
    from .data import load_audio
    from .tts_probe import _wav_bytes
    rng = np.random.default_rng(seed + 991)
    out = []
    for it in items:
        if rng.random() >= frac:
            out.append(it); continue
        x = load_audio(it.source)
        fmt, sub = [('MP3', 'MPEG_LAYER_III'), ('OGG', 'OPUS'), ('OGG', 'VORBIS')][rng.integers(3)]
        b = io.BytesIO()
        try:
            sf.write(b, x, 16000, format=fmt, subtype=sub, compression_level=float(rng.uniform(0.3, 0.95)))
            b.seek(0); y, _ = sf.read(b, dtype='float32')
            out.append(Item(it.key + '_codec', _wav_bytes(y[:len(x)]), it.label, it.meta))
        except Exception:
            out.append(it)
    return out


def freeze_lower(m, k):
    w = m.ssl_model.model
    for mod in (w.feature_extractor, w.feature_projection, w.encoder.pos_conv_embed):
        for p in mod.parameters():
            p.requires_grad_(False)
    for layer in w.encoder.layers[:k]:
        for p in layer.parameters():
            p.requires_grad_(False)
    if getattr(w, 'masked_spec_embed', None) is not None:
        w.masked_spec_embed.requires_grad_(False)


def keep_bn_eval(m):
    bns = [x for x in m.Nested_Res2Net_TDNN.modules() if isinstance(x, torch.nn.modules.batchnorm._BatchNorm)]
    orig = m.train

    def train(mode=True):
        orig(mode)
        for b in bns:
            b.eval()
        return m
    m.train = train


# ------------------------------------------------------------------------------------------- scoring
@torch.no_grad()
def log_odds(model, items, device, workers, bs=32):
    from .engine import _loader
    model.eval(); out = {}
    for x, _, k in _loader(items, bs, workers=workers):
        with torch.autocast('cuda', dtype=torch.float16, enabled=device.startswith('cuda')):
            z = model(x.to(device, non_blocking=True)).float()
        out.update(zip(k, (z[:, 1] - z[:, 0]).cpu().tolist()))
    return out


def eer_of(scores, items, keep=None):
    from .metrics import compute_eer
    its = [it for it in items if keep is None or keep(it)]
    b = np.array([scores[it.key] for it in its if it.label == 1])
    s = np.array([scores[it.key] for it in its if it.label == 0])
    if not len(b) or not len(s):
        return None
    e, t = compute_eer(b, s)
    return {'eer': round(100 * e, 3), 'thr': round(t, 4), 'n_bona': int(len(b)), 'n_spoof': int(len(s))}


def summarize(scores, items, groups):
    """groups: name -> attack names (None = all spoofs). Bona fide always included."""
    return {g: eer_of(scores, items, (lambda it, a=a: it.label == 1 or a is None or it.meta['attack'] in a))
            for g, a in groups.items()}


def evaluate(model, sets, device, workers):
    r = {}
    for name, (items, groups) in sets.items():
        r[name] = summarize(log_odds(model, items, device, workers), items, groups)
    return r


# ------------------------------------------------------------------------------------------- main
def main(argv=None):
    from . import engine
    from .datasets_zoo import get_items
    from .model import load_official_checkpoint
    from .vi_track import load_vsasv, wise_state
    from huggingface_hub import HfApi, hf_hub_download
    p = argparse.ArgumentParser()
    p.add_argument('--work', required=True)
    p.add_argument('cmd', choices=['build_tts', 'run'])
    p.add_argument('--variant', default='V3')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--itw_n', type=int, default=2000)
    p.add_argument('--export', action='store_true', help='upload fp16 weights of the dev-chosen alpha')
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s | %(message)s')
    if a.cmd == 'build_tts':
        print(build_tts(a.work)); return
    dev = 'cuda'; workers = min(8, os.cpu_count() or 2)
    root = os.path.join(a.work, 'vi_track2'); os.makedirs(root, exist_ok=True)
    tag = f'{a.variant}_s{a.seed}'
    cfg = VARIANTS[a.variant]; lr = cfg.get('lr', 1e-6)
    vs, tts = load_vsasv(a.work), load_tts(a.work)
    vsg = {'pooled': None, 'voice_conversion': ('voice_conversion',), 'adversarial_attack': ('adversarial_attack',),
           'replay': ('replay',)}
    dev_sets = {'vsasv_dev': (vs['dev'], vsg), 'tts_dev': (tts['vi_dev'], {'pooled': None})}
    test_sets = {'vsasv_test': (vs['test'], vsg),
                 'tts_vi': (tts['vi_test'], {'pooled': None, 'seen': SEEN_VI, 'unseen': UNSEEN_VI,
                                             **{s: (s,) for s in SEEN_VI + UNSEEN_VI}}),
                 'tts_en': (tts['en_test'], {'pooled': None, **{s: (s,) for s in UNSEEN_EN}}),
                 'itw_subset': (get_items(f'hfbench:InTheWild@{a.itw_n}'), {'pooled': None})}
    train = list(vs['train'])
    if cfg.get('drop'):
        train = [it for it in train if it.label == 1 or it.meta.get('attack') != cfg['drop']]
    if cfg.get('tts'):
        train += tts['vi_train']
    if cfg.get('rehearsal'):
        from .data import balanced_subset
        train += balanced_subset(get_items('asv19:train'), cfg['rehearsal'], seed=a.seed)
    if cfg.get('codec'):
        train = codec_augment(train, a.seed)
    dev_items = list(vs['dev']) + tts['vi_dev']
    ck = hf_hub_download('SpeechAntiSpoofingBenchmarks/Nes2Net', 'nes2net_x_DF1.65.pth')
    engine.set_seed(a.seed)
    frz, fl = cfg.get('freeze_ssl', False), cfg.get('freeze_layers', 0)
    m = load_official_checkpoint(ck, gradient_checkpointing=not (frz or fl), freeze_ssl=frz)
    if fl:
        freeze_lower(m, fl)
    if cfg.get('bn_eval'):
        keep_bn_eval(m)
    res = {'variant': a.variant, 'seed': a.seed, 'cfg': cfg, 'lr': lr, 'epochs': a.epochs, 'alphas': ALPHAS,
           'n_train': len(train), 'n_train_bona': sum(i.label for i in train),
           'n_trainable': sum(x.numel() for x in m.parameters() if x.requires_grad)}
    out = os.path.join(root, f'ft_{tag}'); t0 = time.time()
    res['history'] = engine.train(m, train, dev_items, out, epochs=a.epochs, lr=lr, bs=12, algo=4, val_aug=False,
                                  device=dev, amp=True, workers=workers, resume=False, keep_best_k=1, log_every=100,
                                  eval_bs=48, bn_recal_batches=0)
    res['train_min'] = round((time.time() - t0) / 60, 1)
    m.load_state_dict(torch.load(os.path.join(out, 'best_eer.pth'), map_location='cpu')); m.to(dev)
    ft_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    orig_sd = load_official_checkpoint(ck).state_dict()
    res['dev'], res['test'] = {}, {}
    for al in ALPHAS:
        m.load_state_dict(wise_state(ft_sd, orig_sd, al)); m.to(dev)
        res['dev'][str(al)] = evaluate(m, dev_sets, dev, workers)
        res['test'][str(al)] = evaluate(m, test_sets, dev, workers)
        log.info('%s alpha %.2f: dev vsasv %s tts %s | test vsasv %s tts_vi %s tts_en %s itw %s', tag, al,
                 *[res[k][str(al)][s]['pooled']['eer'] for k, s in (('dev', 'vsasv_dev'), ('dev', 'tts_dev'),
                   ('test', 'vsasv_test'), ('test', 'tts_vi'), ('test', 'tts_en'), ('test', 'itw_subset'))])
        _save(res, root, tag)
    # alpha chosen on dev: mean of VSASV-dev and TTS-dev pooled EER (both domains count equally)
    crit = {al: (res['dev'][str(al)]['vsasv_dev']['pooled']['eer'] + res['dev'][str(al)]['tts_dev']['pooled']['eer']) / 2
            for al in ALPHAS}
    best = min(crit, key=crit.get)
    m.load_state_dict(wise_state(ft_sd, orig_sd, best)); m.to(dev)
    dev_all = list(vs['dev']) + tts['vi_dev']
    thr = eer_of(log_odds(m, dev_all, dev, workers), dev_all)
    res['chosen'] = {'alpha': best, 'dev_criterion': {str(k): round(v, 3) for k, v in crit.items()},
                     'dev_threshold_log_odds': thr['thr'], 'dev_eer_at_threshold': thr['eer'],
                     'test': res['test'][str(best)]}
    _save(res, root, tag)
    if a.export:
        pth = os.path.join(root, f'{tag}_a{best:g}.fp16.pth')
        torch.save({k: (v.half() if v.is_floating_point() else v).cpu() for k, v in m.state_dict().items()}, pth)
        HfApi().upload_file(path_or_fileobj=pth, path_in_repo=f'demo_weights/{tag}_a{best:g}.fp16.pth', repo_id=REPO,
                            commit_message=f'demo weights {tag} alpha {best}')
        json.dump({'file': f'demo_weights/{tag}_a{best:g}.fp16.pth', 'alpha': best, 'threshold': thr['thr']},
                  open(os.path.join(root, f'{tag}_export.json'), 'w'))
        HfApi().upload_file(path_or_fileobj=os.path.join(root, f'{tag}_export.json'),
                            path_in_repo=f'demo_weights/{tag}_export.json', repo_id=REPO, commit_message='export meta')


def _save(res, root, tag):
    from huggingface_hub import HfApi
    rp = os.path.join(root, f'{tag}.json')
    json.dump(res, open(rp, 'w'), indent=1, default=str)
    try:
        HfApi().upload_file(path_or_fileobj=rp, path_in_repo=f'runB3_vitrack2/{tag}.json', repo_id=REPO,
                            commit_message=f'vi_track2 {tag}')
    except Exception as e:
        log.warning('upload failed: %r', e)


if __name__ == '__main__':
    main()
