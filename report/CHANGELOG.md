# Results changelog

Newest first. One entry per manifest version.

## v27 · 2026-11-29T14:32+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- Regenerate: Fig. dev EER, Training section
- Note: WiSE-FT over 3 seeds (V0 vs alpha 0.75): VSASV 7.14/7.83/6.27 -> 5.96/7.53/5.51 (better on every seed); ITW 8.25/9.75/8.50 -> 6.50/7.81/7.05 (better on every seed); TTS-FLEURS 16.8/5.8/7.2 -> 12.1/9.5/5.8 (mixed). V0_s0/V0_s1 are reruns on other hosts (not bit-identical to the first runs; first-run numbers are in git history). alpha 0.6 hurts replay (23-28%), alpha 0.9 is close to V0.
- Note: runB3 training stopped after epoch 75 (marker runB3/STOPPED_AT_75); eval75 (fast + itwfull) running. Quick diagnostics: runB3_quick/cont.json (released ckpt continued on LA19, vast) and runB3_quick/crops.json (long-utterance scoring, Kaggle).
- Note: **REGENERATE REPORT AND SLIDES NOW** from `report/FINDINGS.md` (new file: conclusions, key tables with their summary.json keys, caveats, report + slide outline). New summary keys: `vi_track.runs` (V0/V1/V2 3 seeds, 10-epoch, back-end-only, WiSE-FT), `quick_exp.runs` (continue-train diagnostic, short-utterance scoring). Still PENDING (fill later, a new version will be logged): `english_epoch75`, `quick_exp.runs.cont` epochs 1-2, `quick_exp.runs.crops.runB3_last_state`.
- Regenerate: Table I (released column + epoch-75 column), new subsection on short-utterance scoring, Vietnamese section (main table FINDINGS.md section 4), Discussion, Limitations, slides (outline in FINDINGS.md section 5).
- Note: FINAL English numbers in: epoch-75 avg (47/42/67) LA19 0.35, ITW 4 s 13.55, ITW full 17.12, DF10 4.69 (epoch 50: 0.35/14.95/17.67/4.49). quick_exp cont: released ckpt ITW 4 s 8.65 -> 8.72 -> 9.05 after 1-2 epochs of our loop (loop is not broken). FINDINGS.md section 1 updated; no PENDING rows left.
- Regenerate: Table I epoch-75 column, reproducibility discussion.
- Note: **Report agent: start now.** FINDINGS.md sections 1-6 are final (round 1 + English + demo). Round 2 (`vi_track2`) is running; it will arrive as FINDINGS section 7 with its own CHANGELOG entry. Keep a placeholder subsection "Round 2" in the Vietnamese section.
- Note: **Round 2 draft in FINDINGS.md section 7** (V0, V3 x3 final; P2; shortcut check; V4/V5/V6 partial). Seed means: `report/results/vi_track2_table.json`. Regenerate: Vietnamese section, new subsection "TTS-mixed fine-tune", Discussion (ITW cost, attack-type transfer), Limitations.
- Note: **Round 2 final (except V4 seed 0)**: FINDINGS section 7 table updated; best variant **V6** (VSASV + TTS + ASVspoof19 rehearsal): VSASV 6.25, replay 4.7, unseen Vietnamese TTS 0.02, unseen English TTS 6.2, ITW 10.3 (3 seeds). Demo now serves V6 with a dev-chosen threshold; smoke test: English gTTS now detected. Regenerate: Vietnamese round-2 subsection, Discussion, demo paragraph, slides 6-7.
- Note: Round 2 complete: V4 now 3 seeds (VSASV 6.41, replay 5.9, TTS unseen 0.00, TTS-en 6.25, ITW 11.5). V0c not run (Kaggle never assigned a GPU). All vast boxes destroyed; FINDINGS section 7 final and checked against `vi_track2_table.json` / `shortcut.json`.

## v26 · 2026-11-29T13:37+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- `layers` (runB3_eval/partC_layers.csv): new, status done
- Regenerate: Fig. dev EER, Section V (SSL layer study), Training section
- Note: ablation grid and layer study DONE (eval box destroyed). Layers (frozen XLS-R, short back-end training, 3 seeds): ITW EER L8 26.2, L12 27.2, L18 27.0, L24 22.3, mix 25.4 - last layer generalises best. WiSE-FT seed 0/1 confirmation running (alphas 0.6/0.75/0.9). runB3 epoch 71.

## v25 · 2026-11-29T13:24+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- Regenerate: Fig. dev EER, Training section
- Note: KEY RESULT - WiSE-FT (alpha*fine-tuned + (1-alpha)*released) on V0_s2: alpha=0.75 gives VSASV 5.51 (V0_s2 itself 6.27, P0 31.9), TTS-FLEURS 5.80 (V0 7.2, P0 4.9), TTS-VIVOS 2.61, ITW 7.05 (P0 8.5) - removes the TTS forgetting and beats full fine-tuning on VSASV. alpha=0.5: VSASV 9.4 (replay 32), alpha=0.25: 19.6. Replay needs alpha>=0.75. Single seed (s2) - needs seeds 0/1 to confirm.
- Note: V0_e10_s0 equals V0_s0 (best dev EER at epoch 3, selected); V0_s2 (3rd seed): VSASV 6.27, TTS-FLEURS 7.2, ITW 8.5. V0 over 3 seeds: VSASV 7.11/7.79/6.27, TTS-FLEURS 19.9/9.5/7.2 (high variance).

## v24 · 2026-11-29T13:13+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- Regenerate: Fig. dev EER, Training section
- Note: V0_e10_s1 (10-epoch V0, best-dev-EER selection): VSASV 6.26 (3-ep 7.79), TTS-FLEURS 13.6 (9.5), TTS-VIVOS 7.6 (3.4), ITW 9.2 (9.2) - longer FT helps VSASV a little and forgets TTS more.
- Note: V0b_lr1e-05_s0 is SUSPECT: VSASV 33.2 (no better than zero-shot) and TTS probes inverted (FLEURS 87%) - FLEURS bona scores drop below the TTS spoof scores. Could be shortcut learning on VSASV channel cues or a bug in the frozen-SSL path; do not report V0b until checked.

## v23 · 2026-11-29T13:00+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- `ablation` (runB3_eval/partC_ablation.csv): updated, status done
- `official_full` (official_eval/partA_full_results_official.json): updated
- Regenerate: Fig. dev EER, Section V (ablation grid), Table I (released checkpoint column: ITW full, DF all), Training section
- Note: RELEASED checkpoint scored with our code on DF21 all 80 shards: eval-phase EER 1.66% (paper 1.65%) - our evaluation pipeline reproduces the paper's number; all-trials 3.62%. With ITW full 6.31% (paper 5.52/6.60) this localises the English gap to our training run, not the model/eval code.
- Note: VI V0b (back-end-only, XLS-R frozen, lr 1e-4, 3 ep) s0: VSASV 14.3 (P0 31.9, V0 7.1), but TTS-FLEURS 35.7, TTS-VIVOS 32.0, ITW 34.5 - back-end-only adaptation forgets MUCH more than full fine-tuning at this lr (lr 1e-5 run next). V0 10-epoch: dev loss/EER best around epoch 4, then overfits (selection = best dev EER).

## v22 · 2026-11-29T12:49+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- `ablation` (runB3_eval/partC_ablation.csv): updated, status partial
- Regenerate: Fig. dev EER, Section V (ablation grid), Training section

## v21 · 2026-11-29T12:27+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- `ablation` (runB3_eval/partC_ablation.csv): updated, status partial
- Regenerate: Fig. dev EER, Section V (ablation grid), Training section
- Note: queued VI runs: V0_e10_s{0,1} (10-epoch V0), V0b_lr{0.0001,1e-05}_s0 (back-end-only fine-tune, XLS-R frozen), V0_s2 + V0_s2_wise{0.25,0.5,0.75} (WiSE-FT interpolation with the released checkpoint).

## v20 · 2026-11-29T12:15+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- `ablation` (runB3_eval/partC_ablation.csv): updated, status partial
- Regenerate: Fig. dev EER, Section V (ablation grid), Training section
- Note: VI track V2 (+FLEURS/VIVOS bona) s0/s1: VSASV 8.17/8.33, TTS-FLEURS 12.4/11.9, TTS-VIVOS 12.0/12.0, ITW 12.4/13.0 — extra bonafide does NOT fix the TTS forgetting and hurts VSASV/ITW; V0 is the best reduced variant. A 10-epoch V0 fine-tune (V0_e10_s0/s1) is running to test whether longer fine-tuning helps. runB3 epoch 64; ablation at A4_dilation_kernel; released DF21 shard 64/80.

## v19 · 2026-11-29T11:59+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- `ablation` (runB3_eval/partC_ablation.csv): updated, status partial
- Regenerate: Fig. dev EER, Section V (ablation grid), Training section
- Note: VI track V1 (+Precise-BN recal) s0/s1: VSASV 7.21/8.14, TTS-FLEURS 19.9/9.8, ITW 8.4/9.9 — no gain over V0 (within seed noise, slightly worse). BN recal does not help the short Vietnamese fine-tune. Released ckpt DF21 shard 57/80. runB3 epoch 63.

## v18 · 2026-11-29T11:47+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- `ablation` (runB3_eval/partC_ablation.csv): updated, status partial
- Regenerate: Fig. dev EER, Section V (ablation grid), Training section
- Note: ablation moved to A3_pooling; runB3 epoch 62 (val EER 0.13%).

## v17 · 2026-11-29T11:36+00:00 (auto)

- `ablation` (runB3_eval/partC_ablation.csv): updated, status partial
- Regenerate: Section V (ablation grid)
- Note: VI track V0 (fine-tune on VSASV, no BN recal) seeds 0/1: VSASV-test pooled EER 7.11/7.79 (P0 31.9); but TTS FLEURS probe degrades 19.9/9.5 (P0 4.9) — forgetting of TTS detection, high seed variance; ITW subset 8.2/9.2 (P0 8.5). runB3 epoch 61.

## v16 · 2026-11-29T11:24+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- `ablation` (runB3_eval/partC_ablation.csv): updated, status partial
- Regenerate: Fig. dev EER, Section V (ablation grid), Training section
- Note: VI track P0 (released ckpt zero-shot, VSASV speaker-disjoint test subset): pooled EER 31.9% (VC 25.0, adversarial 35.0, replay 76.7 inverted). Differs from the earlier vi_bench VSASV zero-shot (49.5%) because subset/sampling differ — compare V0–V2 against P0, not against vi_bench. runB3 epoch 60.

## v15 · 2026-11-29T11:12+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- `ablation` (runB3_eval/partC_ablation.csv): updated, status partial
- Regenerate: Fig. dev EER, Section V (ablation grid), Training section
- Note: runB3 at epoch 59 (val EER 0.13%); ablation now in A2_se_ratio group; VI track s0 reading VSASV shards (80/94).

## v14 · 2026-11-29T11:00+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- `ablation` (runB3_eval/partC_ablation.csv): updated, status partial
- Regenerate: Fig. dev EER, Section V (ablation grid), Training section
- Note: runB3 continued training reached epoch 57 (val EER 0.12%); ablation grid partial (A1_nest_ratio rows). VI track s0 started building the VSASV subset; s1 waiting.

## v13 · 2026-11-29T10:53+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- `ablation` (runB3_eval/partC_ablation.csv): updated, status partial
- `vi_bench_v2` (runB3_vi2/results.json): updated, status done
- Regenerate: Fig. dev EER, Fine-tune paragraph, Section V (ablation grid), Table III (multi-system Vietnamese), Training section, VSASV paragraph
- Note: KEY RESULT - zero-shot on real Vietnamese data (VSASV, up to 2000 utts per type sampled in 8 shards; public copy = bonafide / voice_conversion / adversarial_attack / replay, no TTS). EER %: released Nes2Net pooled 49.50 (adversarial 37.45, VC 49.55, replay 83.81); runB3 55.01 (37.20 / 62.60 / 79.18); AASIST 55.41 (46.25 / 68.55 / 56.71); runB3 fine-tuned on the FLEURS TTS probe 60.90. All detectors are at or below chance: the English-trained countermeasures do not transfer to these Vietnamese attacks, and the FLEURS-TTS fine-tune does not help (it even hurts). EER > 50% (replay) = scores inverted. This motivates the Vietnamese fine-tuning track (runB3_vitrack, running).
- Note: Vietnamese v2 job finished; its vast box was destroyed.

## v12 · 2026-11-29T10:25+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- `ablation` (runB3_eval/partC_ablation.csv): updated, status partial
- `vi_bench_v2` (runB3_vi2/results.json): updated, status partial
- Regenerate: Fig. dev EER, Fine-tune paragraph, Section V (ablation grid), Table III (multi-system Vietnamese), Training section, VSASV paragraph
- Note: Vietnamese v2 zero-shot + fine-tune done (VSASV running). Fine-tuned runB3 (3 epochs, FLEURS-train vs MMS + gTTS) reaches 0.00% EER on every system including the held-out Edge-TTS voices -> this probe saturates: with FLEURS as the only bona fide source it cannot measure domain shift. VSASV (real Vietnamese data, VC / adversarial / ... attacks) is the meaningful test. v2 ran on vast, not Colab (label fixed).
- Note: epoch 55: dev loss spike 0.4041 / aug 0.6752 with dev EER 0.31% / 0.24% (same kind of one-epoch loss spike as epoch 40, BN recalibration on); watch epoch 56.

## v11 · 2026-11-29T10:21+00:00 (auto)

- `ablation` (runB3_eval/partC_ablation.csv): updated, status partial
- `vi_bench_v2` (runB3_vi2/results.json): updated, status partial
- Regenerate: Fine-tune paragraph, Section V (ablation grid), Table III (multi-system Vietnamese), VSASV paragraph
- Note: D3 complete (balanced ITW subset, 3000 utts; bona mean 3.7 s vs spoof 5.2 s, 58% of utts < 4 s). EER first 4 s / full utterance / mean over 4 s windows: avg 14.73 / 17.47 / 20.00; epoch-50 weights 12.13 / 15.20 / 17.20. By duration (epoch 50, first 4 s vs full): <4 s 14.18 vs 16.25; 4-8 s 8.35 vs 8.59; 8-16 s 10.96 vs 23.09; >=16 s 13.77 vs 32.97. -> Whole-utterance scoring breaks on long files (>8 s) for our model (trained on 4 s crops); multi-window averaging does not fix it; short (<4 s, tiled to 4 s) utterances are the largest error group. The released checkpoint does better on full utterances (6.31%) than at 4 s (8.48%), so our model generalises worse to lengths/conditions unseen in training.
- Note: ITW diagnostics job finished (D1-D3).

## v10 · 2026-11-29T10:14+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- `ablation` (runB3_eval/partC_ablation.csv): updated, status partial
- `itw_diag` (runB3_itwdiag/results.json): updated
- `official_full` (official_eval/partA_full_results_official.json): new
- Regenerate: Fig. dev EER, ITW analysis (checkpoints, BatchNorm variants, long utterances), Section V (ablation grid), Table I (released checkpoint column: ITW full, DF all), Training section
- Note: KEY CHECK - released checkpoint scored with OUR code on ITW full utterance: EER 6.31% (paper: 5.52% best / 6.60% mean over runs). Our evaluation reproduces the paper's ITW level, so the gap of runB3 (17.67% full utt) is in our TRAINED MODEL, not in the evaluation. DF21 all shards for the released checkpoint is running.
- Note: D2 complete. Average 47/42/38: as saved 15.00, recal clean 15.76, recal RawBoost 14.77, AdaBN on ITW (diagnostic) 12.83. For the averaged weights the BN statistics move ITW by up to ~2 points (AdaBN), for single-epoch weights by ~0.6; either way far from the released checkpoint (8.48% at 4 s) -> BN is a secondary factor.
- Note: epoch 54: dev loss 0.0102 / aug 0.0224, dev EER 0.12% / 0.20%.

## v9 · 2026-11-29T10:02+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- `ablation` (runB3_eval/partC_ablation.csv): updated, status partial
- `itw_diag` (runB3_itwdiag/results.json): updated
- Regenerate: Fig. dev EER, ITW analysis (checkpoints, BatchNorm variants, long utterances), Section V (ablation grid), Training section
- Note: D2 (ITW 4 s EER, BatchNorm statistics on fixed weights). Epoch-50 weights: as saved 13.02, recal on clean LA19 13.64, recal on RawBoost LA19 (training procedure) 13.13, AdaBN on unlabeled ITW (diagnostic only) 12.46. Average 47/42/38: as saved 15.00, recal clean 15.76 (rest pending). Conclusion so far: all variants within ~1 point, AdaBN only -0.6 -> BatchNorm statistics are NOT the main cause of the ITW gap; checkpoint choice (D1, +-2 points) and the weights themselves matter more.
- Note: epoch 53: dev loss 0.0384 / aug 0.0727, dev EER 0.12% / 0.12%.

## v8 · 2026-11-29T09:50+00:00 (auto)

- `history_runB3` (runB3/history.json): updated
- `ablation` (runB3_eval/partC_ablation.csv): updated, status partial
- `itw_diag` (runB3_itwdiag/results.json): updated
- Regenerate: Fig. dev EER, ITW analysis (checkpoints, BatchNorm variants, long utterances), Section V (ablation grid), Training section
- Note: D1 complete: runB3 best_eer.pth 12.94%, avg (47/42/38, rebuilt on this box) 15.00% (eval box: 14.95%; same recipe, tiny numeric difference). D2 started: epoch-50 weights with their saved BN stats 13.02%, BN recalibrated on clean LA19 13.64% (other variants pending).
- Note: epoch 52: dev loss 0.0104 / aug 0.0424, dev EER 0.12% / 0.47%.

## v7 · 2026-11-29T09:39+00:00 (auto)

- `ablation` (runB3_eval/partC_ablation.csv): updated, status partial
- `itw_diag` (runB3_itwdiag/results.json): updated
- `vi_bench_v2` (runB3_vi2/results.json): updated, status partial
- Regenerate: Fine-tune paragraph, ITW analysis (checkpoints, BatchNorm variants, long utterances), Section V (ablation grid), Table III (multi-system Vietnamese), VSASV paragraph
- Note: D1 (ITW 4 s EER by checkpoint): runB2 ep22 18.25, runB3 ep38 16.97, ep41 14.07, ep42 15.04, ep47 13.36 (avg of 47/42/38 = 14.95). Trend down with training but +-2 points between neighbouring checkpoints: ITW is very sensitive to which checkpoint is picked, while LA19 dev EER is flat (0.12-0.20%).
- Note: continued training epoch 51 (runB3, after restart from ep50): dev loss 0.0555 / aug 0.1117, dev EER 0.12% / 0.12%.

## v6 · 2026-11-29T09:28+00:00 (auto)

- `english_full` (runB3_eval/partA_full_results_runB3.json): new, status done
- `english_full_partial` (runB3_eval/partA_full_results.json): updated, status done
- `ablation` (runB3_eval/partC_ablation.csv): new, status partial
- `itw_diag` (runB3_itwdiag/results.json): new
- `vi_bench_v2` (runB3_vi2/results.json): new, status partial
- Regenerate: Abstract, Fine-tune paragraph, ITW analysis (checkpoints, BatchNorm variants, long utterances), Section V (ablation grid), Table I (ITW full, DF all, LA21), Table I (in progress), Table III (multi-system Vietnamese), VSASV paragraph
- Note: ASVspoof 2021 LA (all 24 shards): EER 5.45% on all trials; the eval-phase split is not marked in this copy of the data, so no eval-phase number (say so in the table).
- Note: first ITW diagnostic (D1): runB2 epoch-22 weights give ITW 4 s EER 18.25%, vs 14.95% for the epoch-50 average -> ITW improved with training between epochs 22 and 50; training continues to epoch 95 (runB3, started 09:15 UTC, vast).
- Note: ablation grid has started (first rows only; status partial). Vietnamese v2 is running without viXTTS and without VIVOS (both need torchcodec on this box); VSASV will follow.

## v5 · 2026-11-29T09:03+00:00 (auto)

- `english_full_partial` (runB3_eval/partA_full_results.json): updated, status partial
- `vi_bench` (runB3_vi/results.json): updated, status partial
- Regenerate: Fine-tune paragraph, Table I (in progress), Table III (multi-system Vietnamese), VSASV paragraph
- Note: ASVspoof 2021 DF, all 80 shards, final: EER 4.68% on the eval phase (official metric; paper 1.65%), 5.15% on all trials. By vocoder (eval phase): autoregressive neural 7.45%, non-autoregressive neural 3.15%, traditional 3.67%, waveform concatenation 4.04%; codecs 4.27-5.97% (low-bitrate mp3 worst). LA21 is running.
- Note: Colab attempt for the ITW diagnostics / Vietnamese v2 was abandoned (12 GB RAM OOM during BN recalibration; no GPU afterwards) - nothing from it is in the results. Both now run on vast (runB3_itwvi2_logs/).

## v4 · 2026-11-29T08:30+00:00 (auto)

- `vi_bench_v2` (runB3_vi2/results.json): not available yet, status pending
- Regenerate: Fine-tune paragraph, Table III (multi-system Vietnamese), VSASV paragraph

## v3 · 2026-11-29T08:23+00:00 (auto)

- `vi_bench` (runB3_vi/results.json): new, status partial
- Regenerate: Fine-tune paragraph, Table III (multi-system Vietnamese), VSASV paragraph
- Note: zero-shot Vietnamese multi-system results are in (347 FLEURS test sentences per system, 4 s). Pooled EER raw / RMS-norm: released Nes2Net 5.15 / 3.17, runB3 0.58 / 1.12, AASIST 21.90 / 29.65. Per system for runB3 (raw): mms 1.44, gtts 0.00, edge_f 0.00, edge_m 0.58.
- Missing in this version: viXTTS (voice cloning) failed to install in its venv -> held-out set is edge_f + edge_m only; VIVOS (2nd bona fide source) not loadable (dataset script no longer supported) -> raw_vivos_bona absent; VSASV is gated for the token's account -> vsasv_counts empty. Fine-tune stage running.
- Caveat for the text: all bona fide audio is FLEURS; near-zero EERs mean these TTS systems are easy to separate from FLEURS recordings, not that Vietnamese deepfakes in general are solved (no channel/codec variety, no commercial cloning).

## v2 · 2026-11-29T08:12+00:00 (auto)

- `english_full` (runB3_eval/partA_full_results_runB3.json): not available yet, status partial
- `english_full_partial` (runB3_eval/partA_full_results.json): updated, status partial
- Regenerate: Abstract, Table I (ITW full, DF all, LA21), Table I (in progress)
- Note: ITW full utterance is final: EER 17.67% (all trials), worse than the 4 s crop (14.95%) and far from the paper's 5.52%. DF all shards and LA21 still running.

## v1 · 2026-11-29T08:10+00:00 (auto)

- `history_runB2` (runB2/history.json): new
- `history_runB3` (runB3/history.json): new
- `english_avg` (runB3_eval/partB_results.json): new, status done
- `english_full` (runB3_eval/partA_full_results_runB3.json): not available yet, status pending
- `english_full_partial` (runB3_eval/partA_full_results.json): new
- `vi_probe_runB3` (runB3_eval/partVI_results_runB3.json): new
- `vi_probe_official` (runB3_eval/partVI_results_official.json): new
- `ablation` (runB3_eval/partC_ablation.csv): not available yet, status pending
- `layers` (runB3_eval/partC_layers.csv): not available yet, status pending
- `vi_bench` (runB3_vi/results.json): not available yet, status pending
- `notes` (NOTES.md): new
- Regenerate: Abstract, Fig. dev EER, Fine-tune paragraph, Limitations, Reproducibility, Section V (SSL layer study), Section V (ablation grid), Table I (ITW full, DF all, LA21), Table I (LA19, ITW 4s, DF10), Table I (in progress), Table II (Vietnamese probe), Table III (multi-system Vietnamese), Training section, VSASV paragraph

