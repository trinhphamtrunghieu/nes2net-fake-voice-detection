# Ghi chú tái hiện

## 1. Đã kiểm chứng (offline, `pytest tests/`)
| Kiểm tra | Kết quả |
|---|---|
| Back-end Nes2Net-X / Nes2Net khớp code gốc | nạp `state_dict` gốc với `strict=True`, output **trùng bit-for-bit** (max diff = 0) |
| Số tham số back-end | Nes2Net-X 512,039 · Nes2Net 510,769 (paper: 511k) |
| MACs (4 s, 201 khung, chỉ conv/linear) | Nes2Net-X 84.2 M · Nes2Net 53.9 M (paper: 91.35 / 58.11; chênh lệch do hook không đếm BN, SE pooling và các phép nhân phần tử) |
| Chuyển key fairseq → HF | round-trip đủ mọi tensor, 0 missing / 0 unexpected, kể cả `weight_g/weight_v` và kiểu `parametrizations` của weight-norm |
| Front-end | 64,600 mẫu → 201 khung × 1024 |
| RawBoost algo 0–8 | chạy với numpy ≥ 2 (bản gốc lỗi `int(array)`, đã sửa đúng 1 dòng) |
| Pipeline đầy đủ | train → lưu → trung bình checkpoint → score → EER/minDCF/per-attack → cache đặc trưng → ablation (CPU, model tí hon) |

## 2. Khác biệt có chủ đích so với code gốc
| Mục | Code gốc | Repo này | Lý do |
|---|---|---|---|
| Front-end | fairseq `xlsr2_300m.pt` | HF `facebook/wav2vec2-xls-r-300m` (cùng trọng số, đã convert) | fairseq khó cài trên Python ≥ 3.10/Kaggle |
| Masking | `mask=False` | `mask_time_prob=0` | giữ nguyên hành vi |
| Layerdrop | theo cfg fairseq | 0.0 | ổn định; chỉ ảnh hưởng lúc train |
| Precision | fp32 | AMP fp16 (tuỳ chọn) | vừa T4 16 GB |
| Dữ liệu | thư mục LA gốc | HF Hub `Bisher/ASVspoof_2019_LA` (cùng 25,380 / 24,844 / 71,237 câu), hoặc thư mục gốc (`asv19dir:`) | Kaggle tải được trực tiếp |
| Tập test 2021/ITW | flac gốc + keys | parquet `SpeechAntiSpoofingBenchmarks/*` (DF đã re-encode FLAC, PCM giữ nguyên theo build script) | cùng lý do |

## 3. Công thức huấn luyện
* **Paper:** `lr=2.5e-7, batch 12, 100 epoch, RawBoost 4`; mỗi epoch với XLS-R trên T4 mất ~30–40 phút,
  tức ~60 giờ GPU, vượt xa một phiên Kaggle 12 giờ.
* **Kaggle budget (Notebook B):** `lr=1e-6`, dừng sau 8.3 giờ (~12–15 epoch), dev 6,000 câu, trung bình top-3. Preset `paper_train` dùng đúng công thức paper và resume qua nhiều phiên.
  `lr=1e-6` là giá trị dùng cho wav2vec2-AASIST (SSL_Anti-spoofing) và cho bản CtrSVDD của chính tác giả.
* **Colab (`notebooks/nes2net.ipynb`, preset `default`):** `time_budget_h=3.5` mỗi phiên, resume từ Google Drive
  (`engine.train(resume=True, save_every_steps=300, keep_best_k=3)`). Colab free chỉ có 2 CPU, nên RawBoost trên
  CPU là nút cổ chai và epoch chậm hơn Kaggle.
* Đây **không** phải tái lập số liệu đầy đủ. Để so với bảng của paper, hãy dùng phần A (checkpoint chính thức)
  hoặc chạy `scripts/train.py --lr 2.5e-7 --epochs 100` trên GPU riêng.

## 4. Kết quả
Điền sau khi chạy notebook (các file `partA_results.json`, `partC_ablation.csv` trong thư mục `WORK`).

### 4.1 Checkpoint chính thức (`nes2net_x_DF1.65.pth`)
| Tập | Giao thức | EER (repo này) | Paper | Arena |
|---|---|---|---|---|
| ASVspoof2019 LA eval | 4 s | _ | — | 0.13 |
| ASVspoof2021 DF | phase=eval (10/80 shard) | _ | 1.65 | — |
| ASVspoof2021 DF | toàn bộ (10/80 shard) | _ | — | 3.61 (80/80) |
| In-the-Wild | 4 s đầu | _ | — | 8.48 |
| In-the-Wild | cả câu | _ | 5.52* | — |

\* checkpoint ITW tốt nhất của paper là một checkpoint khác (`Nes2Net-X w/o Val Aug`).

### 4.2 Huấn luyện lại (Kaggle budget)
| Tập | EER |
|---|---|
| ASVspoof2019 LA eval | _ |
| In-the-Wild | _ |
| DF eval-phase (10 shard) | _ |

### 4.3 Ablation (frozen XLS-R L24, mean ± std, 3 seed)
Xem `partC_ablation.csv` / `partC_ablation.png`.

## Lỗi dropout của front-end (đã sửa)

Các lần train `paper_train` đầu tiên (thư mục `runB/`) có train loss giảm nhưng val loss tăng, val EER kẹt ở 26–50%.
Nguyên nhân: config HF của `facebook/wav2vec2-xls-r-300m` bật dropout 0.1 (hidden, attention, feat_proj).
File `xlsr2_300m.pt` của fairseq mà code gốc fine-tune lại đặt mọi dropout và layerdrop bằng 0.

| checkpoint chính thức, 1,200 câu train | loss | EER |
|---|---|---|
| chế độ eval | 0.0005 | 0.00% |
| chế độ train, dropout HF 0.1 | 0.96 (RawBoost: 1.37) | 8.6% (18.5%) |
| chế độ train, dropout fairseq 0 | 0.0026 | 0.00% |

Từ bản sửa, `B.ssl_dropout='fairseq'` là mặc định (mọi dropout = 0), và lần train mới ghi vào `runB2/`.

## Cache tập dev đã augment

"val loss w/ aug" cần RawBoost trên toàn bộ 24,844 câu dev. Code gốc augment lại mỗi epoch; trên runtime 2 CPU, lượt này mất khoảng 35 phút trong khi GPU đứng không.
Mặc định giờ là `B.val_aug_cache=True`: dev được augment **một lần** (seed cố định theo từng câu), lưu vào `TMP/dev_aug_*`, rồi các epoch sau đọc lại.
Khác code gốc: bản augment cố định giữa các epoch, nên val loss giữa các epoch so sánh được với nhau. Muốn chạy đúng như code gốc thì đặt `B.val_aug_cache=false`.

## Multi-GPU (DDP) and Hub sync

- **DDP is OFF by default (`B.ddp=False`).** On Kaggle T4 x2 the eval-mode model broke within two epochs
  (epoch 24: train loss 0.014, dev EER 91 %) while the 1-GPU run had been stable; suspected SyncBatchNorm + AMP.
  The code path is kept for experiments (`B.ddp='auto'`).
- `B.ddp='auto'`: with more than one visible GPU (Kaggle "GPU T4 x2"), `run.train` relaunches itself
  with `torchrun` (one process per GPU, `nes2net/ddp.py`). The recipe does not change: the global batch
  stays `B.bs` = 12 (6 per GPU), the weighted CE is normalised over the global batch, BatchNorm is
  synchronised (SyncBatchNorm), and every step sees the same utterances as on one GPU (the
  (seed, epoch) shuffle is dealt round-robin). Validation is sharded; rank 0 writes all files.
  Gradient checkpointing is skipped under DDP (`grad_ckpt='auto'`). If the DDP run exits with an
  error, training falls back to one GPU and resumes from the last saved state. `tests/test_ddp.py`
  checks on CPU that 2 processes give the same losses and weights as 1.
- `B.hub_repo` (paper_train: a private HF repo): with an HF token (env `HF_TOKEN`, or a Kaggle/Colab
  secret `HF_TOKEN`) the run directory is pulled when absent and pushed back (state, `epoch_*.pth`,
  history, logs) at most every 10 min and on exit, so a run can move between Colab, Kaggle and
  rented GPUs. Without a token and without local state, training stops instead of restarting at epoch 1.
- `B.init_from` = {'weights', 'history', 'upto_epoch'} (files in `B.hub_repo`): a run folder with no state yet starts
  from those weights with a fresh optimiser and inherits the history up to that epoch. Used to restart the broken
  runB2 (DDP epochs 23-24) as runB3 from runB2/best_eer.pth (epoch-22 weights).
- `B.bn_recal_batches` (default 200; **deviation from the official code**): before every validation the
  BatchNorm running statistics are recomputed exactly (cumulative average, `engine.recalibrate_bn`) over
  200 training batches with RawBoost as in training; only BN buffers change. Without it the momentum-0.1
  stats follow the last ~10 batches of 12 utterances and the eval-mode output swings: val loss
  0.004 -> 0.15 -> 0.006 within 100 steps at lr 2.5e-7, and runB2/runB3 epoch 24 reported val EER 91-94 %
  although the same weights score 0.2 % on the full dev set once the stats are recalibrated (diagnosed on
  vast.ai 28-29/11, see NOTES.md in the run repo). The earlier "DDP broke eval" diagnosis was this effect.
  `B.bn_recal_batches=0` restores the official behaviour. `eval_trained` also recalibrates the BN stats of the
  averaged checkpoint (averaged weights + averaged stats do not match) and saves it as `<out>/avg.pth`.
- `ckpt.path` (relative to WORK): parts A, A_full and VI score this trained checkpoint (e.g. `runB3/avg.pth`)
  instead of the released one, with the same code. `scripts/vast_eval_runB3.sh` runs the whole evaluation
  (avg + LA19/ITW/DF10, VI zero-shot for both models, ITW full / DF all shards / LA21, ablation grid, layer study).
