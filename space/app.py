"""Nes2Net-X speech anti-spoofing demo (HF Space, ZeroGPU).

Three models, same architecture (wav2vec 2.0 XLS-R 300M + Nes2Net-X):
  paper    official checkpoint (ASVspoof2019 LA + RawBoost), SpeechAntiSpoofingBenchmarks/Nes2Net nes2net_x_DF1.65.pth
  vi_wise  official checkpoint fine-tuned 3 epochs on VSASV, then WiSE-FT: 0.75 * fine-tuned + 0.25 * official
  vi_ft    the same fine-tune without interpolation
  vi_tts   round 2 (V6): VSASV + Vietnamese TTS spoofs (mms, edge) + 3000 ASVspoof19 files, WiSE-FT alpha 0.9;
           default threshold = EER threshold on the dev split
The Vietnamese weights live in the private run repo (demo_weights/*.fp16.pth); the Space reads them with its
HF_TOKEN secret. A model whose weights cannot be loaded is hidden from the menu.
"""
try:                       # ZeroGPU: `spaces` must be imported before torch
    import spaces
except ImportError:        # local run without the HF runtime
    class spaces:          # noqa: N801
        @staticmethod
        def GPU(*a, **k):
            return (lambda f: f) if not (a and callable(a[0])) else a[0]

import logging
import os
import time

import gradio as gr
import numpy as np
import pandas as pd
import torch

from nes2net.data import CUT, load_audio, pad
from nes2net.model import SSLNes2Net, load_official_checkpoint

log = logging.getLogger('app')
CKPT_REPO = os.environ.get('CKPT_REPO', 'SpeechAntiSpoofingBenchmarks/Nes2Net')
CKPT_FILE = os.environ.get('CKPT_FILE', 'nes2net_x_DF1.65.pth')
RUN_REPO = os.environ.get('RUN_REPO', 'trinhphamtrunghieu/nes2net-runs')
MAX_SEC = 60
DEVICE = 'cuda' if (torch.cuda.is_available() or os.environ.get('SPACES_ZERO_GPU')) else 'cpu'

M_PAPER = 'Paper: checkpoint chính thức (ASVspoof 2019 LA)'
M_TTS = 'Tiếng Việt: fine-tune VSASV + TTS (V6, khuyên dùng)'
M_WISE = 'Tiếng Việt: fine-tune VSASV + WiSE-FT α=0.75'
M_FT = 'Tiếng Việt: fine-tune VSASV (chưa nội suy)'
P_PAPER = 'Paper (4 s đầu)'
P_SLIDE = 'Cửa sổ trượt (toàn câu)'


def _fake():
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    from nes2net.frontend import XLSR_300M_CONFIG
    m = SSLNes2Net(pretrained_ssl=False)
    m.ssl_model.model = Wav2Vec2Model(Wav2Vec2Config(**dict(XLSR_300M_CONFIG, num_hidden_layers=1)))
    return m.eval()


def _load_models():
    from huggingface_hub import hf_hub_download
    if os.environ.get('DEMO_FAKE'):          # UI test without the checkpoints
        return {M_PAPER: _fake(), M_TTS: _fake(), M_WISE: _fake()}
    models = {M_PAPER: load_official_checkpoint(hf_hub_download(CKPT_REPO, CKPT_FILE)).eval()}
    tok = os.environ.get('HF_TOKEN')
    for name, f in ((M_TTS, 'demo_weights/V6_s0_a0.9.fp16.pth'), (M_WISE, 'demo_weights/V0_s2_wise0.75.fp16.pth'),
                    (M_FT, 'demo_weights/V0_s2.fp16.pth')):
        try:
            sd = torch.load(hf_hub_download(RUN_REPO, f, token=tok), map_location='cpu')
            m = SSLNes2Net(pretrained_ssl=False)
            m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
            models[name] = m.eval()
        except Exception as e:                # missing token / file: hide this model
            log.warning('cannot load %s (%s): %r', name, f, e)
    return models


# default decision threshold per model (log-odds): EER threshold on the dev split where we have one
THRESHOLDS = {M_TTS: 3.85}

# ZeroGPU rule: load at module scope and move to "cuda" eagerly
MODELS = {k: v.to(DEVICE) for k, v in _load_models().items()}


def _windows(x: np.ndarray, hop: int):
    if len(x) <= CUT:              # short clip: score it as it is (tiling it to 4 s raises the EER, see tab Kết quả)
        return [x], [0.0]
    starts = list(range(0, len(x) - CUT + 1, hop))
    if starts[-1] + CUT < len(x):
        starts.append(len(x) - CUT)
    return [x[s:s + CUT] for s in starts], [s / 16000 for s in starts]


def _infer(model, wins) -> np.ndarray:
    with torch.no_grad():
        if len({len(w) for w in wins}) > 1:
            return np.concatenate([_infer(model, [w]) for w in wins])
        x = torch.from_numpy(np.stack(wins)).float().to(DEVICE)
        return torch.cat([model(x[i:i + 16]) for i in range(0, len(x), 16)]).float().cpu().numpy()


@spaces.GPU(duration=40)
def detect_spoof(audio_path: str, model_name: str = M_PAPER, mode: str = P_SLIDE, threshold: float = 0.0):
    """Detect whether a speech recording is bona fide (real human) or spoofed (TTS / voice conversion).

    Args:
        audio_path: path or URL to an audio file (wav/flac/mp3), any sample rate; first 60 s are used.
        model_name: which checkpoint to use: the paper's official checkpoint, or the Vietnamese fine-tune
            (with or without WiSE-FT interpolation).
        mode: 'Paper (4 s đầu)' scores only the first 4.04 s (official protocol, short clips repeated to 4 s);
              'Cửa sổ trượt (toàn câu)' averages 4.04 s windows with 2 s hop; clips shorter than 4 s are scored as they are.
        threshold: decision threshold on the mean log-odds (bona fide minus spoof logit); above it => bona fide.

    Returns:
        A markdown verdict, and a table of P(bona fide) per window over time.
    """
    if audio_path is None:
        return 'Tải lên hoặc ghi âm một đoạn audio.', None
    model = MODELS.get(model_name) or MODELS[M_PAPER]
    x = load_audio(audio_path)
    dur = len(x) / 16000
    if dur < 0.3:
        return 'Audio ngắn hơn 0.3 s, mô hình không chấm được.', None
    x = x[: 16000 * MAX_SEC]
    t0 = time.perf_counter()
    if mode.startswith('Paper'):
        wins, starts = [pad(x, CUT)], [0.0]
    else:
        wins, starts = _windows(x, hop=CUT // 2)
    logits = _infer(model, wins)
    score = logits[:, 1] - logits[:, 0]
    p_bona = 1 / (1 + np.exp(-score))
    s = float(score.mean())
    verdict = 'BONA FIDE (giọng thật)' if s >= threshold else 'SPOOF (giọng giả hoặc tổng hợp)'
    md = (f"### {verdict}\n"
          f"- Mô hình: {model_name}\n"
          f"- Log-odds trung bình: **{s:+.3f}** (ngưỡng {threshold:+.2f}; lớn hơn ngưỡng thì là giọng thật)\n"
          f"- P(bona fide) trung bình (softmax, chưa hiệu chỉnh): **{p_bona.mean():.3f}**\n"
          f"- Audio dài {dur:.1f} s, chấm {len(wins)} cửa sổ, mất {time.perf_counter() - t0:.2f} s")
    return md, pd.DataFrame({'t (s)': starts, 'P(bona fide)': p_bona.round(4).tolist()})


DESC = """
**Nes2Net-X** ([Liu et al., IEEE T-IFS 2025](https://arxiv.org/abs/2504.05657)) gắn một back-end *Nested Res2Net*
khoảng 511k tham số lên đặc trưng 1024 chiều của wav2vec 2.0 XLS-R, không qua lớp giảm chiều.
Demo có ba mô hình: checkpoint chính thức của paper và hai bản chúng tôi thích nghi cho tiếng Việt.
Code và báo cáo: [GitHub](https://github.com/trinhphamtrunghieu/nes2net-fake-voice-detection) (nhánh `feat/vi-zeroshot`).

⚠️ Demo phục vụ nghiên cứu, không dùng làm bằng chứng pháp lý. Xem tab *Giới hạn* trước khi đọc kết quả.
"""

RESULTS = """
Số liệu là EER (%), càng thấp càng tốt. Chi tiết và cách tái tạo nằm trong `report/FINDINGS.md` của repo.

### 1. Tái lập paper
Chúng tôi chấm checkpoint chính thức bằng code của mình:

| Tập | Paper | Checkpoint chính thức, code của chúng tôi | Mô hình chúng tôi tự train (epoch 50) |
|---|---|---|---|
| ASVspoof 2021 DF, phase eval | 1.65 | **1.66** | 4.68 |
| In-the-Wild, cả câu | 5.52 | 6.31 | 17.67 |
| ASVspoof 2019 LA eval | | 0.13 | 0.35 |

Code đánh giá cho lại đúng số của paper. Khoảng cách nằm ở lần train của chúng tôi: train thêm tới epoch 75
không làm dev EER giảm (0.11 đến 0.16).

### 2. Audio ngắn hơn 4 s
Giao thức gốc lặp audio ngắn cho đủ 4 s. Trên 3000 câu In-the-Wild, checkpoint chính thức cho:

| Cách chấm | Tất cả | Câu < 4 s |
|---|---|---|
| 4 s đầu (lặp câu ngắn) | 8.40 | 10.73 |
| Cả câu, không lặp | **5.73** | **7.35** |
| Cửa sổ 4 s, bước 2 s | 8.20 | 10.68 |

Vì vậy chế độ *Cửa sổ trượt* của demo chấm nguyên câu khi audio ngắn hơn 4 s.

### 3. Tiếng Việt (VSASV, người nói không trùng với tập train)
Trung bình 3 seed:

| Mô hình | VSASV | Replay | TTS (FLEURS) | TTS (VIVOS) | In-the-Wild |
|---|---|---|---|---|---|
| Checkpoint chính thức, zero-shot | 31.86 | 76.7 | **4.90** | 4.88 | 8.50 |
| Fine-tune 3 epoch (V0) | 7.08 | **4.05** | 9.92 | 4.74 | 8.83 |
| V0 + WiSE-FT α=0.75 | **6.33** | 11.45 | 9.13 | **2.85** | **7.12** |

- Checkpoint chính thức nhận ra TTS tiếng Việt nhưng thua voice conversion, adversarial và replay. Khó khăn nằm ở
  loại tấn công nhiều hơn ở ngôn ngữ.
- Fine-tune 3 epoch trên 12.6k câu VSASV đưa EER từ 31.9 xuống 7.1. Mô hình quên bớt khả năng bắt TTS.
- WiSE-FT trộn 75% trọng số fine-tune với 25% checkpoint gốc. Cách này hạ EER VSASV và In-the-Wild ở cả 3 seed,
  đổi lại replay kém đi (tập replay chỉ có 120 câu).
- Không giúp: tính lại BatchNorm (V1), thêm giọng thật FLEURS/VIVOS (V2), fine-tune 10 epoch (overfit sau
  epoch 3 đến 4), chỉ train back-end.

### 4. Ablation và layer
Với XLS-R đóng băng, layer cuối (L24) cho EER In-the-Wild thấp nhất: 22.3, so với 26 đến 27 ở L8, L12, L18.
Kết quả này khớp với lựa chọn của paper.
"""

LIMITS = """
- Checkpoint chính thức chỉ học các hệ giả mạo của ASVspoof 2019 LA (tiếng Anh, giọng đọc sạch, TTS và VC từ
  khoảng 2018). Mô hình tổng quát kém sang hệ TTS chưa gặp khi train. Ví dụ, một câu Google TTS tiếng Anh vẫn bị
  chấm là giọng thật. Nhiễu, nhạc nền và nén codec cũng làm độ chính xác giảm.
- Bản tiếng Việt học từ bản công khai của VSASV: chưa có TTS, voice conversion chỉ từ 10 người nói. Chúng tôi
  mới chạy 3 seed.
- P(bona fide) là softmax chưa hiệu chỉnh, không phải xác suất thật. Ngưỡng 0 chưa tối ưu cho dữ liệu của bạn.
- Chế độ *Paper* giữ nguyên giao thức gốc (4 s đầu, lặp câu ngắn) để so với số trong paper.
"""

ABOUT = """
### Kiến trúc
`waveform 16 kHz → XLS-R 300M (24 layer, 1024 chiều) → Nes2Net-X → mean pooling → FC(2)`

Nes2Net chia 1024 kênh thành 8 nhóm ở tầng ngoài. Nhóm i nhận `x_i + y_{i-1}` rồi qua một khối Res2Net bên trong
(scale 8, có SE). Bản X thay phép cộng ở tầng trong bằng tổng có trọng số học được.

### Ba mô hình
* **Paper:** checkpoint chính thức `nes2net_x_DF1.65.pth`.
* **Tiếng Việt, fine-tune:** checkpoint chính thức train thêm 3 epoch trên VSASV (lr 1e-6, RawBoost, chọn theo
  EER trên tập dev VSASV).
* **Tiếng Việt, WiSE-FT:** `0.75 × fine-tune + 0.25 × chính thức`, không train thêm.

### Hai chế độ chấm
* **Paper (4 s đầu):** giao thức chính thức, lấy 64,600 mẫu đầu và lặp câu ngắn cho đủ.
* **Cửa sổ trượt:** cửa sổ 4 s, bước 2 s, lấy trung bình. Câu ngắn hơn 4 s được chấm nguyên câu.
  Biểu đồ theo thời gian giúp bạn thấy đoạn nào bị nghi là giả.
"""

CSS = """
#col-container { max-width: 1100px; margin: 0 auto; }
.dark .gradio-container { color: var(--body-text-color); }
"""

with gr.Blocks(title='Nes2Net-X anti-spoofing') as demo:
    with gr.Column(elem_id='col-container'):
        gr.Markdown('# 🎙️ Nes2Net-X: phát hiện giọng nói giả mạo')
        gr.Markdown(DESC)
        with gr.Tab('Demo'):
            with gr.Row():
                with gr.Column():
                    inp = gr.Audio(sources=['upload', 'microphone'], type='filepath', label='Audio (wav/flac/mp3)')
                    mdl = gr.Radio(list(MODELS), value=M_PAPER, label='Mô hình')
                    mode = gr.Radio([P_PAPER, P_SLIDE], value=P_SLIDE, label='Cách chấm')
                    thr = gr.Slider(-5, 8, value=THRESHOLDS.get(M_PAPER, 0.0), step=0.05,
                                    label='Ngưỡng log-odds (đổi theo mô hình; V6 dùng ngưỡng chọn trên tập dev)')
                    btn = gr.Button('Phân tích', variant='primary')
                with gr.Column():
                    out = gr.Markdown()
                    plot = gr.LinePlot(x='t (s)', y='P(bona fide)', y_lim=[0, 1], label='P(bona fide) theo thời gian')
            mdl.change(lambda m: THRESHOLDS.get(m, 0.0), mdl, thr, api_name=False)
            btn.click(detect_spoof, [inp, mdl, mode, thr], [out, plot], api_name='detect_spoof')
        with gr.Tab('Kết quả thí nghiệm'):
            gr.Markdown(RESULTS)
        with gr.Tab('Giới hạn'):
            gr.Markdown(LIMITS)
        with gr.Tab('Giới thiệu'):
            gr.Markdown(ABOUT)

if __name__ == '__main__':
    try:
        import mcp  # noqa: F401  (gradio[mcp] extra)
        _mcp = True
    except ImportError:
        _mcp = False
    demo.queue(max_size=16).launch(mcp_server=_mcp, theme=gr.themes.Citrus(), css=CSS)
