"""Run in a SEPARATE venv with coqui-tts (it pins transformers < 5): clone each FLEURS vi test speaker
with capleaf/viXTTS and write <out>/<row id>.flac (16 kHz), the layout nes2net.vi_bench expects.
Rows are selected exactly like tts_probe.load_fleurs (first occurrence of each sentence)."""
import io, os, sys
import numpy as np, soundfile as sf, librosa, pyarrow.parquet as pq, torch
from huggingface_hub import hf_hub_download, snapshot_download

out = sys.argv[1]; split = sys.argv[2] if len(sys.argv) > 2 else 'test'
os.makedirs(out, exist_ok=True)
p = hf_hub_download('google/fleurs', f'parquet-data/vi_vn/{split}-00000-of-00001.parquet', repo_type='dataset')
rows, seen = [], set()
for r in pq.read_table(p).to_pylist():
    t = (r.get('raw_transcription') or r.get('transcription') or '').strip()
    if not t or t in seen:
        continue
    seen.add(t); rows.append(r)
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts
d = snapshot_download('capleaf/viXTTS')
cfg = XttsConfig(); cfg.load_json(os.path.join(d, 'config.json'))
m = Xtts.init_from_config(cfg); m.load_checkpoint(cfg, checkpoint_dir=d, use_deepspeed=False); m.cuda().eval()
ok = 0
for k, r in enumerate(rows):
    f = os.path.join(out, f'{r["id"]}.flac')
    if os.path.exists(f):
        continue
    try:
        a = r['audio']; x, fs = sf.read(io.BytesIO(a['bytes']), dtype='float32')
        x = x.mean(1) if x.ndim > 1 else x
        ref = '/tmp/_ref.wav'; sf.write(ref, x[:fs * 8], fs)
        lat, spk = m.get_conditioning_latents(audio_path=[ref], gpt_cond_len=6, max_ref_length=8)
        y = m.inference(r['raw_transcription'].strip(), 'vi', lat, spk, temperature=0.7, enable_text_splitting=True)['wav']
        y = librosa.resample(np.asarray(y, np.float32), orig_sr=24000, target_sr=16000)
        if len(y) >= 1600:
            sf.write(f, y, 16000, format='FLAC'); ok += 1
    except Exception as e:
        print('skip', r['id'], repr(e)[:120], flush=True)
    if (k + 1) % 50 == 0:
        print(f'vixtts {k + 1}/{len(rows)} ({ok} ok)', flush=True)
print('vixtts done', ok, flush=True)
