# Vietnamese track: plan (agreed 29/11/2026)

Goal: (1) measure how the **released Nes2Net-X checkpoint** (best English model, our evaluation reproduces the paper:
ITW full 6.31%) transfers to Vietnamese; (2) test whether **our changes to the author's pipeline** help on Vietnamese,
with controlled comparisons. The English reproduction (runB3, training to epoch 95) is reported separately as a
reproducibility study.

## Why the FLEURS-vs-TTS probe is not enough

All bona fide audio comes from one corpus (FLEURS). A 3-epoch fine-tune reaches 0.00% EER on every TTS system,
including held-out Edge-TTS voices: the model can learn "FLEURS vs not FLEURS". It stays as a sanity probe only.

## Data

| Source | Role | Notes |
| --- | --- | --- |
| VSASV (public HF copy, gated, access granted) | main real-data benchmark | spoof utt_types incl. voice_conversion, adversarial_attack (census pending); speaker-disjoint split 70/10/20 by speaker id |
| FLEURS vi + VIVOS test | bona fide, two more recording domains | breaks the single-source shortcut |
| MMS-TTS, gTTS, Edge-TTS (f/m), viXTTS cloning | TTS / cloning spoofs on FLEURS sentences | viXTTS on Kaggle (vast env lacked torchcodec) |

## Protocols

- **P0 zero-shot**: released ckpt, runB3, AASIST on VSASV-test (per attack type + pooled) and on the TTS probe with
  FLEURS and VIVOS bona fide.
- **P1 in-domain fine-tune**: released ckpt fine-tuned on VSASV-train (all types) → VSASV-test.
- **P2 leave-one-attack-out**: fine-tune without one spoof type, test on it (generalisation to unseen attacks).
- **P3 cross-source**: fine-tune on VSASV, test on the TTS probe (FLEURS / VIVOS bona fide), and the reverse.

## Variants (same protocol, same data, 2-3 seeds each, mean ± std)

| Id | Change on the author's fine-tuning pipeline | Motivation (from the English study) |
| --- | --- | --- |
| V0 | baseline: official recipe (RawBoost 4, momentum BatchNorm), init = released ckpt | reference |
| V1 | + exact BatchNorm recalibration before validation / for averaged checkpoints | our fix; D2 showed BN moves ITW by up to ~2 points |
| V2 | + multi-source bona fide (VSASV + FLEURS + VIVOS) | removes the source shortcut seen on the FLEURS probe |
| V3 | + codec / telephony augmentation (mp3/opus, 8 kHz band-limit) | real Vietnamese scam calls are telephone audio; DF21 errors highest on low-bitrate mp3 |
| V4 | + variable-length crops (2-8 s) for training | D3: whole-utterance scoring fails on long files after 4 s-only training |

Metric: EER (%) per VSASV attack type, pooled, and on held-out attacks / sources; minDCF where defined.

## Compute

Kaggle first (free; HF token inside the private kernel, never in git); vast only if Kaggle is unavailable.
Each fine-tune run ~1-1.5 h on one T4 for ~20k utterances × 3 epochs; 5 variants × 2-3 seeds ≈ 15-20 GPU-hours.

## Status

- [x] P0 on the FLEURS probe (v1/v2), saturated as explained above
- [ ] VSASV census + P0 on VSASV (running on vast, Vietnamese v2 job)
- [ ] viXTTS + VIVOS on Kaggle
- [ ] VSASV speaker-disjoint split + fine-tune runner (`nes2net/vi_bench.py` extension), V0-V4, P1-P3
