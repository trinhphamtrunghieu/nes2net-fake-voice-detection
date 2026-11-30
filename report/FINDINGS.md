# Findings (29/11/2026, evening) — source for regenerating the report and the slides

> **All sections are final (29/11 18:20 UTC).** Section 7 (round 2: TTS-mixed fine-tune, codec augmentation,
> partial XLS-R freezing, rehearsal, leave-one-attack-out, alpha and threshold chosen on dev) is running and will
> be added as a new section + CHANGELOG entry (expected 29/11 ~18:30 UTC). Leave a placeholder subsection for it.

Every number below is in `report/results/summary.json` (key in brackets) or `report/results/raw/`. EER in %.
Numbers marked **PENDING** (none left at 15:05 UTC) are still being computed; take them from `summary.json` once `status` is `done`
(see `report/CHANGELOG.md` for when they land). Read this file together with `AGENT_GUIDE.md`.

## Story in one paragraph

The released Nes2Net-X checkpoint reproduces the paper with our code (DF21 1.66 vs 1.65), so the model and the
evaluation pipeline are right; our own training run does not reach the paper's ITW numbers (epoch 75: ITW full
17.1 vs 5.5), and continuing the released checkpoint with our loop keeps it good, so the English gap lies in the
training run, not in the code. On Vietnamese, the released model detects Vietnamese TTS well but fails on the attack types of
VSASV (voice conversion, adversarial, replay): the domain shift is in the attack types more than in the language.
A short fine-tune on VSASV fixes most of it (31.9 -> ~7); none of our pipeline changes (Precise BN, extra bona fide,
longer fine-tune, back-end-only) helps, but weight-space interpolation with the released checkpoint (WiSE-FT,
alpha 0.75) improves VSASV and ITW on all 3 seeds.

## 1. Reproducibility (English)

| What | Value | Key |
| --- | --- | --- |
| Released ckpt, DF21 all 80 shards, eval phase | **1.66** (paper 1.65); all trials 3.62 | `english.released_ckpt_full["DF21 all shards"]` |
| Released ckpt, ITW full utterance | **6.31** (paper 5.52 best / 6.60 mean) | `english.released_ckpt_full["ITW full utt"]` |
| Ours, epoch-50 avg (47/42/38): LA19 / ITW 4 s / ITW full / DF21 eval phase / LA21 | 0.35 / 14.95 / 17.67 / 4.68 / 5.45 | `english` |
| Ours, epoch-75 avg (47/42/67): LA19 / ITW 4 s / ITW full / DF21 10 shards | 0.35 / 13.55 / 17.12 / 4.69 (epoch 50: 0.35 / 14.95 / 17.67 / 4.49) | `english_epoch75` |
| Dev EER epochs 50 -> 75 | flat at 0.11-0.16; best dev loss still epoch 47 | `training` |
| Continue-training the released ckpt on LA19 with our loop (ITW@4000, 4 s, per epoch) | epoch 0 = 8.65, epoch 1 = 8.72, epoch 2 = 9.05 (LA19 dev EER 0.00) | `quick_exp.runs.cont` |

Reading: training 25 more epochs (50 -> 75) closes little of the gap (ITW full 17.7 -> 17.1, paper 5.5). Our loop
does not damage a good model: the released checkpoint stays at ~8.7-9.1 on ITW after 2 epochs of our training (slow
drift, +0.4). So the gap comes from the run itself (from-scratch optimisation path, seed, recipe details the paper
does not give), not from a bug in the training step, the data loader or the evaluation.

## 2. Inference detail: how long and short utterances are scored (new)

Released ckpt, ITW subset of 3000 (`quick_exp.runs.crops.released`, by duration bucket):

| Scoring | all | <4 s (n=1742) | 4-8 s | 8-16 s | >=16 s |
| --- | --- | --- | --- | --- | --- |
| first 4 s (short files tiled to 4 s) | 8.40 | 10.73 | 4.06 | 5.23 | 2.17 |
| full utterance | **5.73** | **7.35** | 4.06 | 5.00 | 2.17 |
| multicrop, tiled remainder | 11.47 | 10.68 | 9.94 | 8.09 | 13.77 |
| overlapping 4 s windows, hop 2 s | 8.20 | 10.68 | 3.73 | 4.05 | 1.09 |

Our model (`quick_exp.runs.crops.runB3_last_state`, last_state at epoch ~74-75 when the job started):

| Scoring | all | <4 s | 4-8 s | 8-16 s | >=16 s |
| --- | --- | --- | --- | --- | --- |
| first 4 s | 13.33 | 16.01 | 7.00 | 10.96 | 17.03 |
| full utterance | 14.53 | 15.73 | 11.06 | 26.91 | 17.03 |
| multicrop, tiled remainder | 17.80 | 16.13 | 18.85 | 18.82 | 15.94 |
| overlapping 4 s windows, hop 2 s | 14.20 | 16.13 | 9.47 | 9.05 | 1.09 |

Findings: (a) for the released model most of the 4 s vs full-utterance gap comes from **files shorter than 4 s,
which are tiled (repeated) to 4 s**; scoring them unpadded is much better (10.7 -> 7.4). (b) Our model is weak on
short files whatever the scoring (~16) and breaks on long files when scored as one full utterance (8-16 s: 26.9),
while overlapping 4 s windows fix the long files (9.0 / 1.1). So the English gap of our model is mostly on short
clips, not a scoring artefact. (c) Old tiled multicrop is the worst mode for both models. Caveat: the HF demo
(space/app.py) still tiles clips shorter than 4 s.

## 3. Ablation and layer study (frozen-SSL short training, 3 seeds; `ablation`, `layers`)

- Layers, ITW EER: L8 26.2, L12 27.2, L18 27.0, **L24 22.3**, mix(8,12,18,24) 25.4 -> last layer generalises best,
  consistent with the paper's choice.
- Ablation grid A0-A5 (baselines, nest ratio, SE ratio, pooling, dilation/kernel, connections): see table rows.
  These are small-budget runs (frozen XLS-R, 6000 utts): use them for relative comparisons only.

## 4. Vietnamese track (`vi_track.runs`, protocol in VI_PLAN.md)

Test sets: VSASV test (speaker-disjoint, 3000 bona / 1500 VC / 1500 adversarial / 120 replay), TTS probe
(FLEURS / VIVOS bona fide vs mms, gtts, edge_f, edge_m), ITW subset 2000 (English forgetting check).

| Run | VSASV pooled | replay | TTS FLEURS | TTS VIVOS | ITW | seeds |
| --- | --- | --- | --- | --- | --- | --- |
| P0 released, zero-shot | 31.86 | 76.7 (inverted) | 4.90 | 4.88 | 8.50 | - |
| V0 author's FT, 3 ep (mean) | 7.08 | 4.05 | 9.92 | 4.74 | 8.83 | 3 |
| V1 + Precise BN | 7.21 / 8.14 | 3.4 / 5.9 | 19.9 / 9.8 | 7.5 / 4.7 | 8.4 / 9.9 | 2 |
| V2 + FLEURS/VIVOS bona | 8.17 / 8.33 | 4.2 / 2.7 | 12.4 / 11.9 | 12.0 / 12.0 | 12.4 / 13.0 | 2 |
| V0, 10 ep (best-dev selection) | 7.11 / 6.26 | 3.5 / 1.7 | 19.8 / 13.6 | 7.5 / 7.6 | 8.2 / 9.2 | 2 |
| V0b back-end only, lr 1e-4 | 14.30 | 10.8 | 35.7 | 32.0 | 34.5 | 1 |
| V0b back-end only, lr 1e-5 | 33.20 | 18.3 | 87.0 | 78.0 | 65.1 | 1, **SUSPECT** |
| **WiSE-FT alpha 0.75 (mean)** | **6.33** | 11.45 | 9.13 | **2.85** | **7.12** | 3 |
| WiSE-FT alpha 0.6 (mean) | 8.30 | 25.6 | 8.36 | 3.03 | 6.37 | 2 |
| WiSE-FT alpha 0.9 (mean) | 6.65 | 5.46 | 11.13 | 3.55 | 8.18 | 2 |

Per seed (V0 -> WiSE 0.75): VSASV 7.14/7.83/6.27 -> 5.96/7.53/5.51 and ITW 8.25/9.75/8.50 -> 6.50/7.81/7.05 —
better on **every** seed; TTS FLEURS 16.8/5.8/7.2 -> 12.1/9.5/5.8 (mixed); **replay gets worse**
4.2/4.8/3.2 -> 11.0/14.2/9.2 (only 120 replay trials).

Conclusions:
1. Domain shift = attack types (VC / adversarial / replay), not language: the released model already detects
   Vietnamese TTS (4.9; AASIST 21.9 in `vi_bench`).
2. A 3-epoch fine-tune on 12.6k VSASV utterances gives the largest gain (31.9 -> 7.1) without hurting ITW, but
   increases TTS-probe EER (forgetting) with high seed variance.
3. Our pipeline changes do not help on Vietnamese: Precise BN = no effect; extra bona fide = worse; 10 epochs =
   overfits after epoch 3-4; back-end-only = forgets much more (lr 1e-5 run suspect, do not report as a finding).
4. WiSE-FT alpha 0.75: best VSASV and ITW on all seeds (no forgetting of English, even better than zero-shot) and
   better TTS-VIVOS; costs replay (and alpha <= 0.6 breaks replay). The trade-off is controlled by alpha.

Caveats for the text: the public VSASV copy has no TTS and the train VC comes from 10 speakers; 2-3 seeds; replay
has 120 trials; V0_s0/V0_s1 in `summary.json` are reruns on other hosts (not bit-identical to the first runs, which
are in git history and agree within ~0.1 on VSASV).

## 5. What to regenerate

- **Report** (`report/ieee/report.tex`): Table I add released column (DF21 1.66, ITW full 6.31) and epoch-75
  column; new subsection "Scoring of short utterances" (section 2 above); Vietnamese section rewritten around
  the table in section 4 (P0 -> V0 -> variants -> WiSE-FT); Discussion: reproducibility (model/eval reproduced,
  training not) + attack-type shift + WiSE-FT trade-off (replay); Limitations as in the caveats.
- **Slides** (for the demo video), suggested order: (1) problem and Nes2Net-X; (2) reproduction: released ckpt
  = paper, our training = gap; (3) ablation + layers; (4) short-utterance scoring finding; (5) Vietnamese:
  zero-shot fails on VC/replay, works on TTS; (6) fine-tune + WiSE-FT table (3 seeds); (7) demo (HF Space);
  (8) limitations and next steps (TTS-mixed fine-tune, partial XLS-R freezing, fix V0b, more seeds).

## 6. HF Space demo (redeployed 29/11 15:07 UTC from this branch)

Three models: paper checkpoint, Vietnamese fine-tune (V0 seed 2 re-trained for export), V0 + WiSE-FT 0.75
(weights: HF run repo `demo_weights/`). Sliding mode scores clips shorter than 4 s without tiling. Tabs:
Demo, Kết quả thí nghiệm, Giới hạn, Giới thiệu. Smoke test (`runB3_quick_logs/demo_smoke2.txt`, log-odds, > 0 = bona):

| Clip | Paper | WiSE-FT 0.75 | Fine-tune |
| --- | --- | --- | --- |
| LibriSpeech real | +9.68 | +9.14 | +4.66 |
| gTTS Vietnamese | -4.24 | -3.29 | -4.67 |
| gTTS English (US) | +3.85 (miss) | +6.68 (miss) | +2.80 (miss) |
| gTTS English (UK) | +8.80 (miss) | +7.21 (miss) | +2.86 (miss) |

All three models accept English Google TTS as bona fide: adapting to VSASV (no TTS in its public copy) does not fix
unseen modern TTS. Next step: TTS-mixed fine-tune with a held-out TTS system (anecdotal: 2 clips).

## 7. Round 2: TTS-mixed fine-tune and variants (final, 29/11 18:20 UTC)

Design: `nes2net/vi_track2.py` docstring. All runs: released checkpoint -> 3 epochs on VSASV (+ variant data), WiSE-FT
alphas 0.5-1.0 scored; **alpha and decision threshold chosen on dev only** (mean of VSASV-dev and TTS-dev pooled
EER). Test: `vsasv_test`; `tts_vi` = FLEURS-vi test bona vs mms, edge_f (**seen** in V3+ training) and gtts, edge_m
(**unseen**); `tts_en` = FLEURS-en test bona vs gtts_en, edge_en (unseen; the demo failure case); `itw_subset` 2000.
Keys: `summary.json` -> `vi_track2.runs`; seed means in `report/results/vi_track2_table.json`
(`python scripts/vi2_table.py`). Note V0 here is re-run under the new dev (VSASV dev + TTS dev): use these V0
numbers, not round 1's, when comparing with V3.

Mean ± std over seeds, **dev-chosen alpha** (EER %):

| Variant | seeds | VSASV | replay | TTS-vi seen | TTS-vi unseen | TTS-en (unseen) | ITW | chosen alpha |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V0 VSASV only | 3 | 7.38 ± 1.39 | 20.2 ± 11.9 | 5.76 | 7.49 | 35.8 ± 11.8 | **6.98** | 0.5 / 0.6 / 0.9 |
| **V3 + TTS spoofs** | 3 | 6.76 ± 0.53 | 6.71 | **0.02** | **0.00** | **6.58 ± 1.96** | 12.17 ± 1.67 | 1.0 / 1.0 / 0.75 |
| V4 V3 + codec aug | 3 | 6.41 ± 0.59 | 5.90 ± 2.40 | 0.00 | 0.00 | 6.25 ± 2.50 | 11.53 ± 1.25 | 0.75 / 0.9 / 0.9 |
| V5 V3 + XLS-R 0-11 frozen | 3 | 9.22 ± 1.51 | 23.8 ± 6.9 | 0.86 | 0.41 | 20.9 ± 6.4 | 8.54 ± 0.98 | 0.75 / 0.75 / 0.6 |
| **V6 V3 + ASVspoof19 rehearsal** | 3 | **6.25 ± 0.78** | **4.72 ± 0.44** | 0.00 | 0.02 | **6.22 ± 1.75** | 10.32 ± 0.67 | 0.9 / 0.9 / 0.9 |

At alpha 1.0 (no interpolation): V0 VSASV 6.72, TTS-vi unseen 14.1, TTS-en 25.1, ITW 8.97; V3 7.11 / 0.02 / 8.89 /
13.25. At alpha 0.75: V0 5.88 / 9.51 / 41.3 / 7.10; V3 7.78 / 0.02 / 5.69 / 9.60 (`vi_track2_table.json`).

P2, leave one attack type out of training (V3 recipe, seed 0, alpha 1.0): without adversarial attacks VSASV
**16.1** (adversarial is not learned from the other types); without voice conversion VSASV 9.1.

**Shortcut check** (`quick_exp.runs.shortcut`, `runB3_quick/shortcut.json`): is V3 detecting TTS or just "FLEURS
recording = bona fide"? EER of Vietnamese TTS against bona fide from OTHER sources, V3 seed 0 (alpha 1):
FLEURS bona 0.00, **VIVOS bona 0.28, VSASV bona 0.29** (released: 4.9 / 4.9 / 27.2; V0 s2: 8.9 / 5.0 / 3.1). Mean
log-odds of bona fide stay similar across sources (FLEURS 3.6, VIVOS 3.2, VSASV 4.2, ITW 3.1) while TTS spoofs drop
to -13.6 (V0: -2.4). So V3 learned TTS artefacts, not the FLEURS channel.

Reading:
1. Adding ~2000 Vietnamese TTS files (two systems) to the fine-tune removes the TTS forgetting and generalises to
   **unseen** TTS systems, Vietnamese (gtts, edge_m: 0.0) and English (gTTS/Edge en: 35.8 -> 6.6), with VSASV unchanged.
2. Cost: ITW (English in-the-wild) gets worse (7.0 -> 12.2). The shortcut check rules out a recording-channel
   artefact. **V6 (rehearsal with 3000 ASVspoof19 files) is the best variant**: best VSASV (6.25) and replay (4.7),
   TTS unseen ~0, English TTS 6.2, and recovers part of the ITW cost (10.3); its dev-chosen alpha is 0.9 on all 3 seeds.
   Codec augmentation (V4) is close to V6 on VSASV/TTS but worse on ITW (11.5); none of our test sets is
   codec-degraded, so this test cannot show its intended benefit.
6. V0c (frozen XLS-R + BN in eval mode, debug of round-1 V0b) was NOT run: the Kaggle kernel never got a GPU
   (queued > 2.5 h) and was deleted to keep vast credit. The round-1 V0b result stays unexplained.
3. Dev-chosen alpha: V0 picks small alphas (forgetting matters on TTS-dev); V3 picks 0.75-1.0 (little to forget).
4. Freezing the lower half of XLS-R (V5) hurts VSASV/replay/English TTS: the lower layers must adapt.
5. Adversarial attacks are the type that does not transfer from the others (P2).

Demo (Space redeployed 18:08 UTC): model "Tiếng Việt: fine-tune VSASV + TTS (V6, khuyên dùng)" = V6 seed 0, alpha 0.9,
default threshold 3.85 (dev EER threshold, `demo_weights/V6_s0_export.json`). Smoke test
(`runB3_quick_logs/demo_smoke3.txt`, log-odds; bona fide if above the model's threshold):

| Clip | Paper (thr 0) | V6 (thr 3.85) |
| --- | --- | --- |
| LibriSpeech real | +9.68 bona | +7.22 bona |
| gTTS Vietnamese | -4.50 spoof | -12.34 spoof |
| gTTS English (US) | +5.86 **bona (miss)** | +1.27 spoof |
| gTTS English (UK) | +8.80 **bona (miss)** | +2.63 spoof |

V6 fixes the demo failure on these clips, with a small margin to the threshold (2 clips: anecdotal).
