"""Vietnamese domain-shift study: several TTS / voice-cloning systems, several detectors, zero-shot
and after a short Vietnamese fine-tune with HELD-OUT spoofing systems.

Protocol (text-matched, as in tts_probe):
  bona fide  FLEURS vi_vn (read speech). train / validation / test splits are disjoint in sentences
             and speakers. Optional second bona source: VIVOS test (other microphones/speakers), to
             see how much the bona fide *recording domain* alone moves the scores.
  spoof      the same sentences from each system in SYSTEMS (skipped with a log line if it cannot
             be installed / reached on this box):
               mms      facebook/mms-tts-vie (VITS)              seen in fine-tune
               gtts     Google Translate TTS (gTTS)             seen in fine-tune
               edge_f   Microsoft Edge neural TTS, vi-VN-HoaiMyNeural   held out
               edge_m   Microsoft Edge neural TTS, vi-VN-NamMinhNeural  held out
               vixtts   capleaf/viXTTS voice cloning of the FLEURS speaker   held out
  detectors  official Nes2Net-X checkpoint, our runB3 (avg.pth), AASIST (clovaai, ASVspoof2019 LA);
             + runB3 fine-tuned on FLEURS-train bona vs {mms, gtts} (``finetune``).
Metrics: EER per spoof system against all test bona fide, pooled over all systems and over the
held-out systems; every item is also scored RMS-normalised (level cue removed).

Run on a GPU box:  python -m nes2net.vi_bench --work WORK [--stages synth,score,finetune,score_ft]
Results: WORK/vi_bench/results.json (+ per-model score files).
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import os
import time

import numpy as np
import soundfile as sf
import torch

from .data import Item
from .tts_probe import _rms_norm, _wav_bytes, load_fleurs

log = logging.getLogger('nes2net.vi_bench')
SEEN = ('mms', 'gtts')
HELD_OUT = ('edge_f', 'edge_m', 'vixtts')
SYSTEMS = SEEN + HELD_OUT


def _to16k(path_or_bytes) -> np.ndarray:
    import librosa
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
    try:
        x, fs = sf.read(src, dtype='float32')
    except Exception:                                   # mp3 on an old libsndfile
        if hasattr(src, 'seek'):
            src.seek(0)
        x, fs = librosa.load(src, sr=None, mono=True)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != 16000:
        x = librosa.resample(x, orig_sr=fs, target_sr=16000)
    return np.ascontiguousarray(x, dtype=np.float32)


# ----------------------------------------------------------------------------------------- systems
def _batch_mms(texts, device):
    from .tts_probe import mms_tts
    f = mms_tts('facebook/mms-tts-vie', device)
    return [f(t) for t in texts]


def _batch_gtts(texts, device, workers=8, lang='vi'):
    from concurrent.futures import ThreadPoolExecutor
    from gtts import gTTS

    def one(t):
        for k in range(4):
            try:
                buf = io.BytesIO(); gTTS(t, lang=lang, timeout=20).write_to_fp(buf)
                return _to16k(buf.getvalue())
            except Exception as e:
                time.sleep(2 + 3 * k); err = e
        log.warning('gtts failed: %s', err); return None
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, texts))


def _batch_edge(texts, device, voice, conc=8):
    import edge_tts

    async def one(t, sem):
        async with sem:
            for k in range(2):
                try:
                    async def get():
                        buf = bytearray()
                        async for ch in edge_tts.Communicate(t, voice).stream():
                            if ch['type'] == 'audio':
                                buf += ch['data']
                        return bytes(buf)
                    return _to16k(await asyncio.wait_for(get(), timeout=30))
                except Exception as e:
                    await asyncio.sleep(1 + k); err = e
            log.warning('edge %s failed: %s', voice, err); return None

    async def run():
        sem = asyncio.Semaphore(conc)
        return await asyncio.gather(*[one(t, sem) for t in texts])
    return asyncio.run(run())


def _batch_vixtts(texts, device, refs):
    """capleaf/viXTTS (XTTS-v2 fine-tuned for Vietnamese): clone the bona fide speaker of each row."""
    from huggingface_hub import snapshot_download
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts
    d = snapshot_download('capleaf/viXTTS')
    cfg = XttsConfig(); cfg.load_json(os.path.join(d, 'config.json'))
    m = Xtts.init_from_config(cfg); m.load_checkpoint(cfg, checkpoint_dir=d, use_deepspeed=False)
    m.to(device).eval()
    out = []
    for t, ref in zip(texts, refs):
        try:
            p = '/tmp/_vixtts_ref.wav'; sf.write(p, ref[:16000 * 8], 16000)
            lat, spk = m.get_conditioning_latents(audio_path=[p], gpt_cond_len=6, max_ref_length=8)
            y = m.inference(t, 'vi', lat, spk, temperature=0.7, enable_text_splitting=True)['wav']
            import librosa
            out.append(librosa.resample(np.asarray(y, np.float32), orig_sr=24000, target_sr=16000))
        except Exception as e:
            log.warning('vixtts failed on one sentence: %s', e); out.append(None)
    del m; torch.cuda.empty_cache()
    return out


def synthesize(system: str, rows, cache: str, device='cuda'):
    """Cache FLAC per (system, row id). Returns {row id: path}. A system that cannot run is skipped."""
    d = os.path.join(cache, system); os.makedirs(d, exist_ok=True)
    todo = [r for r in rows if not os.path.exists(os.path.join(d, f'{r["id"]}.flac'))]
    if todo:
        t0 = time.time()
        try:
            texts = [r['text'] for r in todo]
            if system == 'mms':
                ys = _batch_mms(texts, device)
            elif system == 'gtts':
                ys = _batch_gtts(texts, device)
            elif system == 'edge_f':
                ys = _batch_edge(texts, device, 'vi-VN-HoaiMyNeural')
            elif system == 'edge_m':
                ys = _batch_edge(texts, device, 'vi-VN-NamMinhNeural')
            elif system == 'gtts_en':
                ys = _batch_gtts(texts, device, lang='en')
            elif system == 'edge_en':
                ys = _batch_edge(texts, device, 'en-US-AriaNeural')
            elif system == 'vixtts':
                ys = _batch_vixtts(texts, device, [r['audio'] for r in todo])
            else:
                raise ValueError(system)
        except Exception as e:                      # missing package / no network: report, go on
            log.warning('system %s unavailable: %r', system, e)
            ys = []
        for r, y in zip(todo, ys):
            if y is not None and len(y) >= 1600:
                sf.write(os.path.join(d, f'{r["id"]}.flac'), y, 16000, format='FLAC')
        log.info('%s: %d/%d new sentences in %.1f min', system, sum(y is not None for y in ys), len(todo),
                 (time.time() - t0) / 60)
    return {r['id']: os.path.join(d, f'{r["id"]}.flac') for r in rows
            if os.path.exists(os.path.join(d, f'{r["id"]}.flac'))}


def load_vivos_test(limit=None) -> list[dict]:
    """VIVOS test (AILAB-VNUHCM/vivos) as a second bona fide source; [] if unavailable."""
    try:
        from datasets import load_dataset
        # the repo ships a loading script (no longer supported); the Hub's parquet conversion has the same data
        from datasets import Audio
        ds = load_dataset('AILAB-VNUHCM/vivos', split='test', revision='refs/convert/parquet')
        ds = ds.cast_column('audio', Audio(decode=False))      # decode ourselves: datasets' decoder needs torchcodec
        rows = []
        for i, r in enumerate(ds):
            x = _to16k(r['audio']['bytes'] if r['audio'].get('bytes') else r['audio']['path'])
            rows.append({'id': f'vivos{i}', 'audio': x})
            if limit and len(rows) >= limit:
                break
        return rows
    except Exception as e:
        log.warning('VIVOS unavailable: %r', e); return []


def make_items(bona_rows, spoof_paths: dict, norm=False, bona_tag='fleurs'):
    f = (lambda x: _rms_norm(x)) if norm else (lambda x: x)
    items = [Item(f'bona_{bona_tag}_{r["id"]}', _wav_bytes(f(r['audio'])), 1, {'attack': '-', 'src': bona_tag})
             for r in bona_rows]
    for sysname, paths in spoof_paths.items():
        for rid, p in paths.items():
            y, _ = sf.read(p, dtype='float32')
            items.append(Item(f'{sysname}_{rid}', _wav_bytes(f(y)), 0, {'attack': sysname}))
    return items


def load_vsasv(n_per_class=2000, repo='hustep-lab/VSASV-Dataset', seed=0, max_shards=8):
    """VSASV (Interspeech 2024) as published on the Hub: count utt_type over all shards (column read
    only), then sample n_per_class bona fide / spoof utterances. The README says the public copy is
    incomplete, so the spoof part may be missing -> items = [] and the counts tell why."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    files = sorted(fs.glob(f'datasets/{repo}/data/*.parquet'))
    counts, where = {}, {}
    for f in files:
        try:
            col = pq.read_table(fs.open(f), columns=['utt_type'])['utt_type'].to_pylist()
        except Exception as e:
            log.warning('vsasv %s: %r', f, e); continue
        for i, t in enumerate(col):
            counts[t] = counts.get(t, 0) + 1
            where.setdefault(t, []).append((f, i))
    log.info('VSASV utt_type counts over %d shards: %s', len(files), counts)
    rng = np.random.default_rng(seed); items = []
    for t, locs in where.items():
        lab = 1 if str(t).lower().startswith('bona') else 0
        # sample inside at most max_shards shards per class: reading the audio column of rows spread over
        # all 432 shards would download most of the 69 GB
        shards = sorted({f for f, _ in locs})
        keep = set(rng.choice(len(shards), size=min(max_shards, len(shards)), replace=False).tolist())
        locs = [l for l in locs if shards.index(l[0]) in keep]
        pick = sorted(rng.choice(len(locs), size=min(n_per_class, len(locs)), replace=False).tolist())
        byf = {}
        for j in pick:
            byf.setdefault(locs[j][0], []).append(locs[j][1])
        for f, rows in byf.items():
            tb = pq.read_table(fs.open(f), columns=['file', 'audio']).take(rows).to_pylist()
            for r in tb:
                x = np.asarray(r['audio']['array'], np.float32)
                if r['audio']['sampling_rate'] != 16000:
                    import librosa; x = librosa.resample(x, orig_sr=r['audio']['sampling_rate'], target_sr=16000)
                items.append(Item(f'vsasv_{t}_{r["file"]}', _wav_bytes(x), lab, {'attack': '-' if lab else str(t)}))
    return {'counts': counts, 'items': items}


# ----------------------------------------------------------------------------------------- detectors
def load_aasist(device, work):
    """clovaai/aasist AASIST trained on ASVspoof 2019 LA (repo weights), wrapped to the same
    interface: wav (B, T) -> logits (B, 2), index 1 = bona fide (AASIST's own convention)."""
    import subprocess, sys
    d = os.path.join(work, '_aasist')
    if not os.path.exists(d):
        subprocess.run(['git', 'clone', '-q', 'https://github.com/clovaai/aasist', d], check=True)
    sys.path.insert(0, d)
    from models.AASIST import Model
    conf = json.load(open(os.path.join(d, 'config', 'AASIST.conf')))
    m = Model(conf['model_config'])
    m.load_state_dict(torch.load(os.path.join(d, 'models', 'weights', 'AASIST.pth'), map_location='cpu'))

    class Wrap(torch.nn.Module):
        def __init__(self, net):
            super().__init__(); self.net = net

        def forward(self, x):
            return self.net(x.float())[1]
    return Wrap(m).to(device).eval()


def load_detector(name, device, work, official_ckpt=('SpeechAntiSpoofingBenchmarks/Nes2Net', 'nes2net_x_DF1.65.pth')):
    from .model import SSLNes2Net, load_official_checkpoint
    if name == 'aasist':
        return load_aasist(device, work)
    if name == 'nes2net_official':
        from huggingface_hub import hf_hub_download
        return load_official_checkpoint(hf_hub_download(*official_ckpt)).to(device).eval()
    path = {'runB3': os.path.join(work, 'runB3', 'avg.pth'),
            'runB3_vi_ft': os.path.join(work, 'vi_bench', 'ft', 'best_eer.pth')}[name]
    sd = torch.load(path, map_location='cpu', weights_only=False); sd = sd.get('model', sd) if 'model' in sd else sd
    m = SSLNes2Net(pretrained_ssl=False); m.load_state_dict(sd)
    return m.to(device).eval()


def score_all(model, items, device, workers, amp):
    from . import engine
    return engine.score(model, items, bs=32, device=device, workers=workers, amp=amp, desc='vi_bench')


def summarize(scores: dict, items) -> dict:
    from .metrics import compute_eer
    s = lambda it: scores[it.key]
    bona = np.array([s(it) for it in items if it.label == 1])
    out = {'n_bona': int(len(bona))}
    att = lambda it: (it.meta or {}).get('attack') or 'spoof'
    systems = sorted({att(it) for it in items if it.label == 0})
    for sysname in systems:
        sp = np.array([s(it) for it in items if it.label == 0 and att(it) == sysname])
        out[sysname] = {'eer': 100 * compute_eer(bona, sp)[0], 'n': int(len(sp)), 'spoof_mean': float(sp.mean())}
    for tag, group in (('pooled_all', systems), ('pooled_held_out', [x for x in systems if x in HELD_OUT]),
                       ('pooled_seen', [x for x in systems if x in SEEN])):
        sp = np.array([s(it) for it in items if it.label == 0 and att(it) in group])
        if len(sp):
            out[tag] = {'eer': 100 * compute_eer(bona, sp)[0], 'n': int(len(sp))}
    out['bona_mean'] = float(bona.mean())
    return out


# ----------------------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--work', required=True)
    p.add_argument('--stages', default='synth,score,finetune,score_ft')
    p.add_argument('--detectors', default='nes2net_official,runB3,aasist')
    p.add_argument('--ft_epochs', type=int, default=3)
    p.add_argument('--ft_lr', type=float, default=1e-6)
    p.add_argument('--limit', type=int, default=None)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s | %(message)s')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    workers = min(8, os.cpu_count() or 2)
    root = os.path.join(a.work, 'vi_bench'); os.makedirs(root, exist_ok=True)
    res_p = os.path.join(root, 'results.json')
    res = json.load(open(res_p)) if os.path.exists(res_p) else {}
    save = lambda: json.dump(res, open(res_p, 'w'), indent=1, ensure_ascii=False)
    stages = a.stages.split(',')
    fl = lambda split: load_fleurs('vi_vn', split, a.limit, os.path.join(root, '_fleurs'))
    test = fl('test')
    cache = os.path.join(root, 'tts')
    spoof_test = {s: synthesize(s, test, os.path.join(cache, 'test'), dev) for s in SYSTEMS}
    spoof_test = {k: v for k, v in spoof_test.items() if v}
    res['systems_available'] = {k: len(v) for k, v in spoof_test.items()}
    res['n_bona_test'] = len(test); save()
    vivos = load_vivos_test(limit=1000)
    sets = {'raw': make_items(test, spoof_test), 'norm': make_items(test, spoof_test, norm=True)}
    if vivos:
        sets['raw_vivos_bona'] = make_items(vivos, spoof_test, bona_tag='vivos')

    def run_scores(dets, tag=''):
        for det in dets:
            try:
                m = load_detector(det, dev, a.work)
            except Exception as e:
                log.warning('detector %s unavailable: %r', det, e); res[f'{det}'] = {'error': repr(e)}; save(); continue
            for sname, items in sets.items():
                sc = score_all(m, items, dev, workers, amp=det != 'aasist')
                with open(os.path.join(root, f'scores_{det}_{sname}.txt'), 'w') as f:
                    for k, v in sc.items():
                        f.write(f'{k} {v}\n')
                res.setdefault(det, {})[sname] = summarize(sc, items)
                log.info('%s %s: %s', det, sname, {k: round(v['eer'], 2) for k, v in res[det][sname].items()
                                                   if isinstance(v, dict) and 'eer' in v})
                save()
            del m; torch.cuda.empty_cache()

    if 'score' in stages:
        run_scores(a.detectors.split(','))
    if 'vsasv' in stages:
        vs = load_vsasv(n_per_class=2000)
        res['vsasv_counts'] = vs.pop('counts'); save()
        if vs['items'] and {it.label for it in vs['items']} == {0, 1}:
            sets.clear(); sets['vsasv'] = vs['items']   # per 'system' = VSASV utt_type (replay, VC, TTS, adversarial...)
            run_scores(a.detectors.split(','))
    if 'finetune' in stages:
        from . import engine
        from .model import SSLNes2Net
        tr_rows, dv_rows = fl('train'), fl('validation')
        tr_sp = {s: synthesize(s, tr_rows, os.path.join(cache, 'train'), dev) for s in SEEN}
        dv_sp = {s: synthesize(s, dv_rows, os.path.join(cache, 'validation'), dev) for s in SEEN}
        tr_items, dv_items = make_items(tr_rows, tr_sp), make_items(dv_rows, dv_sp)
        res['finetune'] = {'n_train': len(tr_items), 'n_dev': len(dv_items), 'seen_systems': list(SEEN),
                           'epochs': a.ft_epochs, 'lr': a.ft_lr, 'init': 'runB3/avg.pth'}; save()
        engine.set_seed(0)
        m = SSLNes2Net('facebook/wav2vec2-xls-r-300m', gradient_checkpointing=True)
        hist = engine.train(m, tr_items, dv_items, os.path.join(root, 'ft'), epochs=a.ft_epochs, lr=a.ft_lr, bs=12,
                            algo=4, val_aug=False, device=dev, amp=True, workers=workers, resume=False,
                            keep_best_k=1, log_every=50, eval_bs=48, bn_recal_batches=200,
                            init_weights=os.path.join(a.work, 'runB3', 'avg.pth'), init_hist=[])
        res['finetune']['history'] = hist; save()
        del m; torch.cuda.empty_cache()
    if 'score_ft' in stages:
        run_scores(['runB3_vi_ft'])
    log.info('vi_bench done -> %s', res_p)


if __name__ == '__main__':
    main()
