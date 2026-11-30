# Nes2Net reproduction: quá trình thực hiện

*Cập nhật: 29/11/2026, 15:00 (GMT+7).* File này ghi lại quá trình làm, các quyết định và các con số đã có, để làm nguồn viết report. Bản paper dạng IEEE ở `report/ieee/report.tex`; các ô đánh dấu TBD sẽ được điền khi các job đánh giá xong. Kết quả thô ở `report/results/raw/`, số đã trích ở `report/results/summary.json`; agent viết report đọc `report/AGENT_GUIDE.md`.

## 1. Mục tiêu

- Tái hiện XLS-R 300M + Nes2Net-X ([arXiv 2504.05657](https://arxiv.org/abs/2504.05657)) theo recipe chính thức: lr 2.5e-7, batch 12, RawBoost 4, weighted CE, chọn model trên toàn bộ LA dev, trung bình 3 epoch tốt nhất.
- Train tới epoch 50 (paper: 100), rồi đánh giá "như trong paper": LA19 eval, ITW (4 s và toàn bộ độ dài), DF (10 shard và toàn bộ), LA21.
- Đánh giá ablation, so sánh lớp SSL, zero-shot tiếng Việt, và domain shift tiếng Việt.

## 2. Các run và checkpoint

| Thư mục (HF `nes2net-runs`) | Epoch | Nơi chạy | Dùng được |
| --- | --- | --- | --- |
| `runB2/` | 1–22 | Colab, Kaggle (1 GPU) | history 1–22; `best_eer.pth` = trọng số epoch 22 |
| `runB2/` (DDP) | 23–24 | Kaggle 2×T4, DDP | **không** (`last_state.pth` hỏng; epoch 23–24 không hợp lệ) |
| `runB3/` | 23–50 | vast.ai RTX 3090 (California, rồi Ukraine) | có; epoch 24–25 có số val **không hợp lệ** (thống kê BatchNorm cũ) |

runB3 khởi tạo từ `runB2/best_eer.pth` (epoch 22), optimizer mới, thừa kế history 1–22 (`B.init_from`).

Checkpoint cuối cùng: `runB3/epoch_38, 41, 42, 47.pth`, `best_eer.pth`; `avg.pth` = trung bình epoch 47, 42, 38 rồi tính lại thống kê BatchNorm.

## 3. Dòng thời gian

1. **Lần đánh giá đầu** (checkpoint train ngắn, trước 50 epoch): LA19 0.67%, ITW 4 s 20.74%, DF10 7.27%.
2. **Colab bị thu hồi runtime sau ~24 h**: mất checkpoint epoch 15, 17–20 vì chỉ nằm trên đĩa runtime. Sửa: đồng bộ mọi state và checkpoint lên HF (`nes2net/hfsync.py`, `HubSync`).
3. **Resume giữa epoch bị xáo lại dữ liệu**: shuffle không cố định theo (seed, epoch). Sửa: `EpochSampler` (resume chính xác, bỏ qua các batch đã train), có test.
4. **Kaggle 2×T4 với DDP**: NCCL watchdog giết job vì rank 0 dựng cache dev trong khi rank 1 chờ. Sửa: làm phần chuẩn bị trước `torchrun`, tăng heartbeat. Sau đó epoch 24 cho dev EER 91% → nghi DDP, tắt DDP, làm runB3 từ epoch 22.
5. **runB3 trên vast.ai (1 GPU) lại "sập" ở epoch 24–25**: dev EER 94.1% / 71.7% dù train loss vẫn thấp. Vậy DDP không phải nguyên nhân.
6. **Chẩn đoán (5 lần chạy ngắn trên vast.ai)**:
   - So trọng số và thống kê BN giữa checkpoint tốt (runB2 ep22) và checkpoint "hỏng" (runB3 giữa ep26): BN chỉ lệch 2–10%, không có NaN.
   - Chấm checkpoint "hỏng" ngoài vòng train ở 4 chế độ (eval fp16/fp32, BN thống kê batch, train): EER 0.2% → trọng số tốt.
   - Cho cùng trọng số qua đúng hàm val của vòng train, toàn bộ dev: loss 0.0080, EER 0.20%.
   - Chạy `engine.train` 4 epoch ngắn: val loss 0.004 → 0.15 → 0.006 trong 100 bước với lr 2.5e-7 (trọng số gần như không đổi), có/không worker như nhau.
   - Tính lại thống kê BN cho trọng số "xấu" cuối epoch: val loss 0.137 → 0.006–0.008.
   - **Kết luận**: thống kê chạy BatchNorm (momentum 0.1, phản ánh ~10 batch RawBoost cuối, mỗi batch 12 mẫu) làm output eval dao động. Hiện tượng "DDP làm hỏng eval" trước đó cũng là lỗi này.
7. **Sửa** (commit `5587cc7`): `engine.recalibrate_bn` tính lại chính xác (trung bình cộng dồn) thống kê BN trên 200 batch train trước mỗi lần val; `B.bn_recal_batches=200`, đặt 0 để về hành vi gốc. Đây là **điểm lệch** so với code gốc. Có test.
8. **runB3 chạy tiếp ep27–50** trên RTX 3090 Ukraine ($0.095/h): dev EER 0.12–0.20%, dev loss tốt nhất 0.0051 (epoch 47). Epoch 40 có val loss vọt lên 0.070 một lần, EER không đổi, epoch sau về 0.0073.
9. **Đánh giá sau epoch 50** (`scripts/vast_eval_runB3.sh`) và **nghiên cứu tiếng Việt** (`scripts/vast_vi_bench.sh`) chạy song song trên 2 máy vast.ai.

## 4. Kết quả đã có

### 4.1 Benchmark chuẩn (EER %)

| Tập test | runB3 avg (ep 47/42/38) | Lần đánh giá đầu | Checkpoint chính thức | Paper |
| --- | --- | --- | --- | --- |
| LA19 eval | 0.35 | 0.67 | 0.13 | — |
| ITW 4 s | 14.95 | 20.74 | 8.48 | — |
| ITW toàn bộ độ dài | đang chạy | — | — | 5.52 |
| DF21, 10 shard | 4.49 | 7.27 | — | — |
| DF21, toàn bộ shard | đang chạy | — | — | 1.65 |
| LA21 | đang chạy | — | — | — |

### 4.2 Zero-shot FLEURS so với MMS-TTS (EER %, đoạn 4 s / toàn bộ độ dài, ~700 mẫu mỗi lớp)

| Probe | Mức âm lượng | runB3 | Checkpoint chính thức |
| --- | --- | --- | --- |
| Tiếng Việt | gốc | 1.73 / 2.02 | 7.20 / 14.12 |
| Tiếng Việt | chuẩn hoá RMS | 2.02 / 2.88 | 4.32 / 8.36 |
| Tiếng Anh đối chứng | gốc | 5.43 / 3.14 | 19.14 / 20.86 |
| Tiếng Anh đối chứng | chuẩn hoá RMS | 7.71 / 6.57 | 9.43 / 9.14 |

Lưu ý khi diễn giải: tiếng Anh đối chứng không dễ hơn tiếng Việt, nên probe này chủ yếu đo độ dễ nhận ra của một hệ TTS (MMS, VITS) so với giọng đọc sạch, chưa tách được ảnh hưởng của ngôn ngữ.

## 5. Đang chạy

- **Đánh giá** (máy vast.ai 63132697): ITW toàn bộ độ dài, DF toàn bộ shard, LA21; sau đó ablation backend (6 nhóm × 3 seed trên đặc trưng XLS-R đóng băng) và so sánh lớp SSL (8, 12, 18, 24, trộn cả bốn).
- **Nghiên cứu domain shift tiếng Việt** (máy vast.ai 63138128, `nes2net/vi_bench.py`):
  - giọng thật FLEURS vi (+ VIVOS test làm nguồn giọng thật thứ hai);
  - giọng giả: MMS-TTS, Google TTS, Edge-TTS nữ/nam, viXTTS nhân bản giọng;
  - mô hình: Nes2Net chính thức, runB3, AASIST (clovaai, train trên LA19);
  - kiểm tra VSASV (README nói bản công khai không đầy đủ; đếm nhãn trước, chỉ chấm nếu có mẫu giả);
  - fine-tune runB3 3 epoch trên FLEURS-train với MMS + Google TTS, chấm trên Edge-TTS và viXTTS (chưa thấy khi fine-tune).

## 6. Công trình liên quan về tiếng Việt / đa ngôn ngữ

- **SEA-Spoof** (arXiv 2509.19865): 6 ngôn ngữ Đông Nam Á gồm tiếng Việt (giọng thật VIVOS), 10 hệ TTS mã nguồn mở + 4 hệ thương mại. MoLEx (train ASVspoof 5/2019, DFADD, FoR): EER tiếng Việt 48.50% trước fine-tune, 0.01% sau fine-tune. Dữ liệu chưa xác nhận đã công bố.
- **LRLspoof** (arXiv 2603.02364): 66 ngôn ngữ, ngôn ngữ là một nguồn domain shift độc lập.
- **VSASV** (Interspeech 2024): >174k câu giả, 164k câu thật, 1.382 người nói; bản HF `hustep-lab/VSASV-Dataset` (~69 GB) được tác giả ghi là không đầy đủ.
- **VLSP 2025 VSASV challenge**: chỉ báo SASV-EER gộp (tốt nhất 17.78% private test, countermeasure XLSR-Conformer+TCM), không có EER riêng của countermeasure.
- Kết luận: không so số trực tiếp với các công trình này được; cần chạy các phương pháp trên cùng dữ liệu, như bảng nhiều hệ TTS trong `vi_bench`.

## 7. Điểm lệch và giới hạn

- 50/100 epoch, 1 seed.
- Tính lại thống kê BatchNorm trước val và cho checkpoint trung bình (khác code gốc).
- Probe tiếng Việt: giọng đọc sạch từ 2 corpus, tối đa 5 hệ tạo giọng, không có codec điện thoại, nén, replay hay dịch vụ nhân bản giọng thương mại.

## 8. Chi phí và hạ tầng

- vast.ai tổng cộng khoảng $3 (kể cả khoảng $1.6 mất do 4 lần dựng máy lỗi trên host tính phí băng thông $0.039/GB). Bài học: kiểm tra `inet_up_cost` / `inet_down_cost` trước khi thuê.
- Image `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` cần: torch ≥ 2.6 (cho transformers 5), gỡ torchvision/torchaudio, nâng brotli/zstandard. Đã gói trong `scripts/vast_onstart.sh`.

## 9. Bản đồ code

| Thành phần | File |
| --- | --- |
| Train, resume, BN recalibration | `nes2net/engine.py` (`EpochSampler`, `recalibrate_bn`, `train`) |
| Điều phối, đánh giá, `ckpt.path` | `nes2net/run.py`, `nes2net/presets.py` |
| Đồng bộ HF | `nes2net/hfsync.py` |
| DDP (tắt mặc định) | `nes2net/ddp.py` |
| Probe FLEURS–TTS | `nes2net/tts_probe.py` |
| Nghiên cứu tiếng Việt | `nes2net/vi_bench.py`, `scripts/vixtts_synth.py` |
| Script vast.ai | `scripts/vast_onstart.sh`, `scripts/vast_eval_runB3.sh`, `scripts/vast_vi_bench.sh` |
| Tài liệu tái hiện | `docs/reproduction.md` |
