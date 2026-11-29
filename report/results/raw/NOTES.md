# nes2net-runs: run notes (maintained by Claude)

## Folders and what is usable
| folder | status | usable parts |
|---|---|---|
| runB2/ | STOPPED 29/11 02:45 GMT+7 — DO NOT USE epochs 23-24 | history epochs 1-22 valid (Colab, 1 GPU); best_eer.pth = epoch-22 weights (EER 0.24%); last_state.pth = DDP epoch 24/25 = BROKEN (eval EER 91%); epoch checkpoints 15,17-20 lost earlier with a recycled Colab runtime |
| runB3/ | ACTIVE again from ep26 (vast 63102802, code 5587cc7, BN recal before val); ep24-25 val invalid — earlier on vast.ai instance 63082380 (RTX 3090, California, 16 CPU, $0.215/h incl. disk, bandwidth $0.0013/GB), code ffe003e, 1 GPU, DDP off. Kaggle v8 failed at start (HF_TOKEN secret not visible) and wrote nothing | starts from runB2/best_eer.pth (epoch 22 weights, fresh Adam), history 1-22 inherited (marked inherited), new epochs 23+ |

## Timeline
- epochs 1-13: Colab T4 (code e97d096), eval of avg(11-13): LA19 eval 0.67%, ITW(4s) 20.74%, DF 10 shards 7.27%
- epochs 14-22: Colab T4 (e97d096 -> 7281c43 from epoch 22); runtime recycled at ~24 h during epoch 23
- epochs 23-24 (runB2): Kaggle v6, DDP 2xT4 (fd40c29), 15 utt/s. Epoch 23 val loss 0.129 / EER 0.55%, epoch 24 val loss 3.65 / EER 91% while train loss 0.014 -> eval-mode broken (suspect SyncBatchNorm + AMP). Session cancelled.
- runB3: Kaggle v8 (a196b68) stopped at start: secret HF_TOKEN not visible to the new version (guard raised, nothing written).
  Started instead on vast.ai (29/11 03:28 GMT+7), same code/config via CLI --set, target epoch 50.
- runB3 epoch 23 (vast 3090): train loss 0.0150, val loss 0.1749/aug 0.3098, val EER 0.55%/aug 0.16% — GOOD (matches pre-DDP trend). ~51 utt/s, 8.5+3.9 = 12.4 min/epoch, ETA epoch 50 ~03:50 UTC 29/11, cost ~$1.2.
- !! runB3 epochs 24-25 COLLAPSED in eval (val EER 94.1% / 71.7%, val loss 4.10 / 2.92) while train loss stays low (0.0150 / 0.0128). Same as runB2 epoch 24 under DDP (90.9%) -> DDP was NOT the cause. Val loss already drifting: ep21 0.015, ep22 0.063, ep23 0.17. runB3 usable: epoch 23 only (but not saved as file; last_state = ep26 mid, eval-broken). Instance 63082380 destroyed 23:05 UTC. Diagnosis instance 63090246 (same 3090 machine): BN running-stat stats + diag_ckpt (eval / bn_batch / train mode EER) on runB2/best_eer vs runB3/last_state; logs -> runB3_diag_logs/.
- DIAG RESULT (23:45 UTC): runB3/last_state.pth (ep26 mid) is GOOD when scored outside the training loop: EER 0.2% on 1000 balanced train + dev utts in eval fp16, eval fp32, bn_batch, train mode (runB2/best_eer same: 0.2/0.4%). BN running stats only 2-10% different. => the WEIGHTS ARE FINE; the epoch-end validation inside engine.train is what reports 94%. runB3 checkpoints are usable. diag3 (instance 63095173): same weights through val_loss with grad_ckpt on/off, after 50 lr-0 train steps, and on the full dev set, to find which in-loop difference breaks it.
- diag3: same weights through engine.val_loss (gc on/off, fresh loader) FULL dev: loss 0.0080, EER 0.20%. diag4: real engine.train 4 short epochs (1200 utts) from those weights: in-loop val == fresh-loader val (val code is CORRECT, workers irrelevant), but val loss swings 0.004 -> 0.15 -> 0.006 within 100 steps at lr 2.5e-7 (both workers=12 and 0). => weights barely move; prime suspect = BatchNorm running stats (momentum 0.1 ~ last ~10 RawBoost batches of bs 12) used in eval. diag5 (instance 63100146, RTX 3090 Ukraine $0.095/h): reproduce the ep3 spike, then recalibrate BN stats (cumulative, 50/200 train batches, RawBoost 4 / clean) and swap in the ep26 BN stats.
- ROOT CAUSE CONFIRMED (diag5, 01:00 UTC): end-of-ep3 weights with training BN stats val loss 0.137; same weights after BN recalibration (cumulative over 50/200 train batches, RawBoost 4 or clean) 0.006-0.008, EER 0.00%; with ep26 BN stats 0.004. => momentum-0.1 BatchNorm running stats. The earlier 'DDP broke eval' (runB2 ep23-24) was the same effect, not DDP. Fix 5587cc7: engine.recalibrate_bn before each validation, B.bn_recal_batches=200 (deviation from official; 0 = off). Tests 58 pass.
- runB3 RESUMED 01:20 UTC on vast instance 63102802 (RTX 3090 Ukraine, $0.095/h) from runB3/last_state (ep26 step 1100), code 5587cc7. runB3 ep24-25 val numbers in history are INVALID (stale BN stats); ep23 val too was pre-fix. Epoch checkpoints from 26 on are judged with recalibrated BN.
- runB3 ep26 (old code, before stop) val 0.0109/0.0119 EER 0.16% (saved, new best). Resumed at ep27 step 1100 (not 26). ep27 (BN recal, 23 s): val 0.0161/0.0290 EER 0.20%. Ukraine 3090: ~45 utt/s, data 0%, ~13.6 min/epoch -> ETA ep50 ~06:50 UTC 29/11, ~$0.5.
- ONLY ONE TRAINER: do not re-run the Kaggle kernel while the vast.ai instance trains runB3.

## Known issues / things to change later (not urgent)
- vast.ai: check inet_up_cost/inet_down_cost before renting (the first A4000 host charged $0.039/GB; ~$1.6 spent on 4 failed setups). Image pytorch 2.5.1 needs: torch>=2.6 for transformers 5, uninstall torchvision/torchaudio, upgrade brotli/zstandard (httpx2 decoder). onstart in Claude workspace /home/claude/vast/onstart.sh mirrors logs to runB3_logs/.
- DDP (2xT4, SyncBatchNorm + AMP) broke eval-mode outputs within 2 epochs -> B.ddp=False by default. To retry DDP: try plain BN (no SyncBN), BN in fp32, or recalibrate BN stats; verify dev EER after 1 epoch.
- HubSync squashes history, so earlier versions of last_state.pth are not recoverable: consider also keeping a per-epoch copy of the last good state (e.g. last_good_state.pth) before overwriting.
- Val loss spikes in the FIRST epoch after every process restart (epochs 14, 22, 23: val loss 0.06-0.15 vs ~0.012-0.025), recovers next epoch.
  CPU test shows save/resume is exact (no AMP, no RawBoost); suspects left: AMP GradScaler on GPU, RawBoost worker RNG after restart,
  real model build path (pretrained XLS-R + fairseq dropout) before load_state_dict. Hieu: no need to investigate since it does not
  affect the averaged model. Possible diagnostic: val loss right after resume, per-step loss for first 200 steps.
- DDP 2xT4 gives ~1.4x of 1 T4 (15 vs 11 utt/s): gradient all-reduce of 316M params over PCIe. Option: DDP fp16 compression hook
  (faster, slightly changes numerics vs 1 GPU) - not applied, to keep the recipe.
- nes2net.hfsync logger lines ("pulled", "synced") are not printed in the notebook output; check HF file times instead.
- Kaggle: P100 retired (falls back to T4); live logs readable via session id (scriptVersionId) with the SDK logs stream.
- Kaggle sessions stop at time_budget 11 h -> re-push the notebook to continue.

## Authorisations
- Hieu 29/11 02:18 GMT+7: full autonomy (git commit/push, Kaggle, vast.ai rentals at reasonable cost) until 29/11 09:00 GMT+7 (02:00 UTC). After that: ask before commit/push.

## Rules for a new session if training goes wrong
- Never write two sessions into the same folder. A restarted/repaired run goes to a NEW folder (runB3, runB4, ...) via
  OVERRIDES {'B': {'out': 'runB3'}}; seed it by copying a known-good last_state.pth / history.json from the old folder.
- Record here which folder/epochs are usable and why.
