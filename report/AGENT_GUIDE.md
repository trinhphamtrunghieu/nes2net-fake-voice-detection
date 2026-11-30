# Guide for the report-writing agent

You write the report of a reproduction of **Nes2Net-X** (wav2vec2 XLS-R 300M + Nes2Net-X back-end,
arXiv [2504.05657](https://arxiv.org/abs/2504.05657)) and a Vietnamese domain-shift study. The experiments are run
by another agent; you only read results and (re)generate the report. Never edit `nes2net/`, `scripts/` or anything
on the Hugging Face run repo.

## 1. Where things are

| What | Where |
| --- | --- |
| Code + report materials | GitHub `trinhphamtrunghieu/nes2net-fake-voice-detection`, branch **`feat/vi-zeroshot`**, folder `report/` |
| Raw results (live, written by the GPU jobs) | HF repo `trinhphamtrunghieu/nes2net-runs` (private; needs an HF token with read access) |
| Numbers to cite, already extracted | `report/results/summary.json` (single source of truth for the report) |
| Verbatim copies of the result files | `report/results/raw/<HF path>` |
| What changed since last time | `report/CHANGELOG.md` (newest first) + `report/manifest.json` (`version`) |
| Process narrative (Vietnamese) | `report/PROCESS.md`: timeline, diagnosis, decisions, deviations, costs |
| **Current findings + what to regenerate (start here)** | `report/FINDINGS.md`: conclusions, the key tables with their `summary.json` keys, caveats, report and slide outline (29/11 evening) |
| Research direction after 29/11 | `report/VI_PLAN.md`: English reproduction = reproducibility study; main contribution = Vietnamese track with the released checkpoint (protocols P0-P3, variants V0-V4) |
| Current paper draft (IEEE LaTeX) | `report/ieee/report.tex` (+ `IEEEtran.cls`); build `cd report/ieee && latexmk -pdf report.tex` |

## 2. Update loop (do this every time you are asked to refresh the report)

1. `git pull origin feat/vi-zeroshot`.
2. Optional, if the experiment agent has not refreshed recently (`manifest.json` → `updated_at` older than ~30 min)
   and you have an HF token: `pip install huggingface_hub && HF_TOKEN=... python scripts/collect_results.py`.
   It downloads the HF result files into `report/results/raw/`, rewrites `summary.json`, bumps
   `manifest.json` → `version` when anything changed and prepends a `CHANGELOG.md` entry. Without a token:
   use the committed files as they are.
3. Read the `version` your report was last built from. It is the first line of `report/ieee/report.tex`:
   `% manifest-version: N`. Read every `CHANGELOG.md` entry with a version greater than N. Each entry lists the
   changed artifacts and a **Regenerate:** line naming the report parts to redo.
4. Redo exactly those parts from `summary.json`, then set the first line of `report.tex` to the new
   `% manifest-version: <manifest.json version>`. Replace every `\tbd` whose number is now available; leave
   `\tbd` where `summary.json` still says `pending`/`partial` (for `partial`, you may give the number with
   "(partial: k/n shards)" only if the user asks).
5. Rebuild the PDF; if you commit, commit only under `report/` (the user decides).

## 3. `summary.json`, key by key

All EERs are **percent**. `status` is `done`, `partial` (job still running, number will change) or `pending`.

| Key | Content | Report part |
| --- | --- | --- |
| `jobs.eval`, `jobs.vi` | GPU job progress: `steps`, `steps_finished`, `all_done`, `failed_steps` | Status only; mention nothing in the paper |
| `training` | `epochs`, `best_dev_loss` [value, epoch], `dev_eer_by_epoch` {epoch: EER}, `invalid_epochs` [24, 25] + reason | Fig. dev EER, Training section |
| `english.averaged_epochs` | Epochs averaged into the evaluated model (`avg.pth`, BN recalibrated) | Results text |
| `english["LA19 eval"]`, `["ITW 4s"]`, `["DF21 10 shards"]` | `eer`, `minDCF`, `n`, `per_attack_eer` | Table I rows 1, 2, 4 |
| `english["ITW full utt"]` | `eer_all_trials` (ITW has no phases: use this) | Table I row 3 (paper: 5.52) |
| `english["DF21 all shards"]` | `eer_eval_phase` = the official DF21 number (paper 1.65); `eer_all_trials` = progress+eval; `breakdown_eer` by codec / vocoder | Table I row 5 |
| `english["LA21"]` | `eer_eval_phase` (official), `breakdown_eer` by codec | Table I row 6 |
| `english.reference` | Fixed comparison numbers: first evaluation, released checkpoint (measured by us), paper | Table I other columns |
| `english_epoch75` | runB3 stopped at epoch 75 (decision 29/11 for the demo deadline), best-3 average: LA19 eval, ITW 4 s, DF10, ITW full utt | Table I extra column "ours, ep. 75"; training-length discussion |
| `english.released_ckpt_full` | Released checkpoint scored by us on ITW full utt and DF21 all shards (eval phase = official metric): checks whether the gap to the paper comes from training or from evaluation | Table I released column, Discussion |
| `vi_probe.runB3`, `vi_probe.released` | `"<probe> \| <raw/norm> \| <4s/full utt>"` → `eer`, `n` | Table II |
| `ablation.rows` | Per (group, cfg): mean / std over 3 seeds of `dev_eer`, `asv19_test_n4000_eer` (LA19 eval subset), `hfbench_InTheWild_n4000_eer` (ITW subset); see `column_meaning` | Section V ablation table |
| `layers.rows` | Per SSL layer set (`L8`, `L12`, `L18`, `L24`, `mix[...]`): mean / std of `dev_eer`, `itw_eer` | Section V layer table/figure |
| `vi_track.runs` | Vietnamese track, one entry per run: `P0` zero-shot; `V0_s<k>`, `V1_s<k>`, `V2_s<k>` 3-epoch fine-tunes; `V0_e10_s<k>` 10 epochs; `V0b_lr<lr>_s0` back-end only (XLS-R frozen; lr 1e-5 run is SUSPECT); `V0_s<k>_wise<alpha>` WiSE-FT interpolation alpha*fine-tuned + (1-alpha)*released. `eval` → `vsasv_test` (per attack + `pooled_all`), `tts_fleurs_bona`, `tts_vivos_bona` (per TTS system, `pooled_all`, `pooled_seen`, `pooled_held_out`), `itw_subset` | Vietnamese section main table (see FINDINGS.md section 4) |
| `quick_exp.runs` | `cont`: released ckpt continued on LA19 with our loop, `itw4s_by_epoch`; `crops`: per model (`released`, `runB3_last_state`) and scoring mode (`first4s`, `full_utt`, `multicrop_tiled`, `overlap_4s_hop2s`) → `all` + duration buckets | Discussion of the English gap; new "scoring of short utterances" subsection |
| `vi_bench` | Multi-system Vietnamese study, see below. `run` says which run: v2 (vast rerun, adds VSASV; viXTTS and VIVOS still missing, planned on Kaggle) supersedes v1 (kept as `vi_bench_v1`) | Table III, VSASV and fine-tune paragraphs |

`vi_bench` layout: `systems_available` {system: sentences synthesised}; `n_bona_test`; for each detector
(`nes2net_official`, `runB3`, `aasist`, `runB3_vi_ft`) and each set (`raw`, `norm`, `raw_vivos_bona`; `vsasv` if
present) → per system `{eer, n, spoof_mean}`, `pooled_all`, `pooled_seen`, `pooled_held_out`, `bona_mean`.
`vsasv_counts` = utt_type census of the public VSASV copy (all 432 shards); the `vsasv` set = up to 2000 utterances per utt_type sampled inside at most 8 shards per type, each spoof utt_type reported like a system; `finetune` = fine-tune config + history.
Systems: `mms`, `gtts` (seen during the fine-tune), `edge_f`, `edge_m`, `vixtts` (held out). A detector with
`{"error": ...}` could not be loaded: say so instead of inventing numbers. A system missing from
`systems_available` could not run on the box: drop its row.

## 4. Facts and caveats that must stay in the report

- **Deviations from the paper**: 75 of 100 epochs (stopped for the demo deadline; the main English numbers are from the epoch-50 average, `english_epoch75` adds epoch 75); one seed; BatchNorm running statistics recomputed exactly over 200
  training batches before every validation and for the averaged checkpoint (`B.bn_recal_batches=200`).
- **Epochs 24–25 are invalid**: their dev EER (94% / 72%) came from stale BatchNorm statistics, not from the
  weights; the same weights score 0.20% once the statistics are recomputed. An earlier hypothesis blamed DDP;
  it was wrong. Plot them as excluded / marked, never as real points of the curve.
- **"Released checkpoint"** = `SpeechAntiSpoofingBenchmarks/Nes2Net` `nes2net_x_DF1.65.pth`, scored by us with the
  same code; **"paper"** = numbers printed in the paper (other checkpoints, best of runs). Do not mix them up.
- **DF10** = eval-phase trials of the first 10 of 80 DF21 shards; only comparable with our own first evaluation.
- **Vietnamese probe (Table II)**: FLEURS read speech vs MMS-TTS, about 700 trials per class. The English control
  is not easier than Vietnamese, so the probe measures one TTS system more than the language. Do not claim
  robustness to Vietnamese deepfakes from it.
- **Fine-tune** (`runB3_vi_ft`): 3 epochs on FLEURS-train vs {MMS, Google TTS}; Edge-TTS and viXTTS are unseen.
  The interesting number is `pooled_held_out` before vs after the fine-tune.
- **Related work** (already in `report.tex`, sources in its bibliography): SEA-Spoof (MoLEx: Vietnamese EER 48.50%
  before, 0.01% after fine-tuning; data release not confirmed), LRLspoof, VSASV (public copy incomplete per its
  README), VLSP 2025 VSASV (only fused SASV-EER, best 17.78%). Their numbers are **not** directly comparable to ours.
- Small test sets: differences of a few tenths of a percent on ~700-trial probes are not significant.
- Never print tokens or keys; never cite numbers that are not in `summary.json` / `raw/`.

## 5. Where the report numbers currently stand

`report/ieee/report.tex` is a complete draft; red `\tbd` marks the numbers still pending. The safest way to
refresh it is to edit that file in place (keep its structure, bibliography and caveats), not to start over,
unless the user asks for a different format.
