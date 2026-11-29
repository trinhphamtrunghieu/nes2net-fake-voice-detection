# Handoff: Nes2Net reproduction + Vietnamese track (for the next agent)

Last update: **2026-11-29 18:20 UTC** (keep this line current). Reader: an agent taking over the experiment
work. Read this file first, then `report/FINDINGS.md` (all results so far), then `report/AGENT_GUIDE.md`.

## 1. The user and the rules

The user is **Hieu** (writes Vietnamese; answer in Vietnamese, short; he reads on his phone).

- **Git:** standing permission to commit and push on branch **`feat/vi-zeroshot`** of
  `github.com/trinhphamtrunghieu/nes2net-fake-voice-detection`. **Never merge to `main`.** (The GitHub Action that
  deploys the Space runs only on `main`; we deploy the Space directly with `HfApi.upload_folder`, see section 5.)
- **Secrets:** the HF token and the vast.ai key must never reach git, never go into a file uploaded to HF, never
  appear in a message. Never `set -x` in a script that has the token in its environment (HF rejected an upload once).
  Embedding the token in a *private* Kaggle/Colab kernel is allowed. Adding the token as a Space secret yourself was
  refused by the permission classifier; Hieu added the Space secret `HF_TOKEN` himself.
- **Compute cost:** prefer free compute (Kaggle, Colab) before renting vast.ai; on vast, destroy a box as soon as
  its job is done, no idle boxes, report the remaining credit when you report status. Credit ~$4.3 at 16:35 UTC.
  **Credit guard (Hieu 29/11 23:33 "cẩn thận hết credit"):** check credit at every monitoring step; < $1.5: tell Hieu;
  < $1.0: destroy the boxes whose remaining jobs are only V6/V4 (box F first, then E, then D) and tell Hieu; never
  let it fall below $0.5; never launch a new box unless credit stays >= $1.5 after its planned spend.
- **Do not bring up requesting the full VSASV dataset from its authors** (Hieu decided against it).
- **Messages to Hieu:** only when a step finishes, on errors, or when he asks; numbers first, no recap of steps.
- **Report writing** is done by another agent from `report/` (it has HF access). Your duty: keep
  `report/results/`, `report/FINDINGS.md` and `report/CHANGELOG.md` current (section 6).

## 1b. Credentials: what you need and how to ask Hieu for it

Nothing secret is in the repo. Check what your session already has before asking. If something is missing, ask
Hieu once with a message listing **only** the items you need (template below). Store each secret in the file named
here with `chmod 600`. Never echo a secret, put it in a command line that gets logged, or commit it.

| Item | Needed for | Scope to ask for | Where it goes | Notes |
| --- | --- | --- | --- | --- |
| **Hugging Face token** (account `trinhphamtrunghieu`) | Reading/writing the private run repo `nes2net-runs`, uploading results/logs/weights, deploying the Space | **Write** (fine-grained: write on `trinhphamtrunghieu/nes2net-runs` and the Space `trinhphamtrunghieu/nes2net-fake-voice-detection`; read on `hustep-lab/VSASV-Dataset`, `SpeechAntiSpoofingBenchmarks/Nes2Net`, `google/fleurs`) | `~/.hf_token` | The same account already accepted the gated VSASV terms. GPU boxes receive it as the `HF_TOKEN` instance env (vast) or embedded in a private Kaggle kernel; both are allowed. |
| **vast.ai API key** | Renting / destroying GPU boxes, reading credit | Account API key (Console → Account → API Keys) | `~/.vast_api_key` | Ask Hieu before spending; he tops up credit himself (ask when credit < ~$1.5). |
| **Kaggle access token** (user `hieutrinh123`) | Free T4 kernels (`kaggle kernels push/status/delete`) | New API token (Kaggle → Settings → API → Create New Token) | `~/.kaggle/access_token` (or `~/.kaggle/kaggle.json`) | Kaggle secrets cannot be set from the API: the HF token is embedded in the private kernel code instead. |
| **GitHub push** to `trinhphamtrunghieu/nes2net-fake-voice-detection` | Commit/push on `feat/vi-zeroshot` | Repo write access through the session's GitHub connection (or a fine-grained PAT with contents:write on this repo only) | session git credentials | Never merge to `main`. |
| **Space secret `HF_TOKEN`** | The Space reading `demo_weights/` from the private run repo | **Read** token | set by Hieu in Space → Settings → Secrets (already done 29/11) | Agents may not add it themselves (refused). |
| Colab (MCP connector, Google account of Hieu) | Optional free GPU | Hieu connects it in the app | n/a | Gave no GPU on 29/11. |

Template (send in Vietnamese, adjust the list):

> Mình cần thêm quyền để chạy tiếp: (1) HF token quyền **write** cho repo `nes2net-runs` và Space demo, (2) vast.ai
> API key. Bạn gửi qua kênh riêng hoặc dán vào file `~/.hf_token`, `~/.vast_api_key` trên máy chạy agent; mình sẽ
> không in ra hay đưa lên git.

## 2. Project in one paragraph

Reproduction of **Nes2Net-X** (arXiv 2504.05657: wav2vec2 XLS-R 300M + Nested Res2Net back-end) on ASVspoof 2019
LA, then a Vietnamese domain-shift study. Our English training run (runB3, stopped at epoch 75) does not reach the
paper (ITW full 17.1 vs 5.5), but the **released checkpoint scored with our code matches the paper (DF21 1.66 vs
1.65)** and continuing it with our training loop keeps it good, so the gap is in our run, not in the code. On
Vietnamese (VSASV public subset, speaker-disjoint split) the released model fails on VC/adversarial/replay (31.9)
while detecting Vietnamese TTS (4.9); a 3-epoch fine-tune gives ~7.1, WiSE-FT alpha 0.75 gives 6.3 and better ITW on
all 3 seeds but worse replay. All three demo models accept English Google TTS as bona fide.

## 3. Where things are

| What | Where |
| --- | --- |
| Code | `nes2net/` (package), `scripts/` (vast onstart scripts, collector), `scripts/ops/` (vast helper + monitor) |
| Round-1 Vietnamese track | `nes2net/vi_track.py` (variants V0, V1, V2, V0b; WiSE-FT; `--export_weights`) |
| **Round-2 Vietnamese track (running)** | `nes2net/vi_track2.py`, docstring = design. Script `scripts/vast_vitrack2.sh` |
| Quick diagnostics | `nes2net/quick_exp.py` (`cont`: continue released ckpt on LA19; `crops`: short/long utterance scoring) |
| Results (raw, live) | HF dataset-like model repo **`trinhphamtrunghieu/nes2net-runs`** (private) |
| Results (extracted) | `report/results/summary.json` + `report/results/raw/` (made by `scripts/collect_results.py`) |
| Findings for the report | `report/FINDINGS.md` (sections 1-6 final, section 7 = round 2 placeholder) |
| Demo | HF Space **`trinhphamtrunghieu/nes2net-fake-voice-detection`** (ZeroGPU), source `space/` |
| Demo weights | HF `nes2net-runs` → `demo_weights/V0_s2.fp16.pth`, `V0_s2_wise0.75.fp16.pth` (round-2 exports land here too) |
| Process narrative (Vietnamese) | `report/PROCESS.md`; plan `report/VI_PLAN.md` |

HF run repo layout (main prefixes): `runB3/` (English training, `STOPPED_AT_75` marker), `runB3_eval*/`,
`official_eval/`, `runB3_vitrack/` (round 1 jsons), `runB3_vitrack2/` (round 2 jsons), `runB3_vitrack2_logs/`
(per-box logs `<K>_vitrack.log`, `<K>_onstart.log`, Kaggle `kaggle_<k>.log`), `runB3_quick/`, `vsasv_subset/`
(VSASV subset tar), `vi_tts2/tts2.tar` (round-2 TTS sets, built by box A), `demo_weights/`.

## 4. Infrastructure: how to run things, and the traps we hit

**vast.ai** (`scripts/ops/vast_launch.py`; keys in `~/.vast_api_key`, `~/.hf_token`, or `VAST_KEY_FILE`/`HF_TOKEN_FILE`):
`search` (cheap 3090s; prefer `down$` <= 0.003/GB, setup pulls ~15-20 GB) · `create <offer> '<env json>' <onstart.sh>`
· `status <id>` · `destroy <id>` · `credit`. Image `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`, disk 120 GB.
- vast **drops env values that start with `--` and splits values on spaces**. Put `JOBS=...` (and `TAG`,
  `EVAL_SETS`, `BUILD_TTS`) as `export` lines at the top of a *copy* of the onstart script instead of the env json.
- Some hosts fail with "unresolvable CDI devices" (no GPU): destroy and pick another offer.
- Offers disappear between search and create (HTTP 400): try the next offer.
- Onstart scripts upload their logs to HF every 3 min (`logsync.py`), so you monitor through HF, not ssh (no ssh
  from the agent sandbox).
- Edge-TTS once hung for 26 min without a timeout; fixed (30 s timeout, 2 tries; gTTS timeout 20 s). gTTS is slow
  (rate limit) on some hosts.

**Kaggle** (CLI `kaggle`, user `hieutrinh123`): private script kernels with `"enable_gpu": true,
"machine_shape": "NvidiaTeslaT4"`, internet on, token embedded in the kernel (never in git; kernel dirs live outside
the repo). `kaggle kernels push -p <dir>`, `kaggle kernels status <user>/<slug>`, delete with
`kaggle kernels delete` (no cancel command). T4 is ~3x slower than a 3090.

**Colab** (Colab MCP): Pro tier, but every GPU `create_runtime` returned FAILED_PRECONDITION today; the 12 GB RAM T4
runtime OOM-killed BN recalibration earlier. Treat Colab as unavailable unless a try succeeds.

**Network from the agent sandbox:** `*.hf.space` is blocked (gradio_client cannot reach the Space); test the Space
from a Kaggle kernel with `gradio_client` (example: smoke-test kernel `hieutrinh123/nes2net-demo-smoke2`, result
`runB3_quick_logs/demo_smoke2.txt`).

## 5. Demo (HF Space)

`space/app.py`: three models (paper checkpoint; Vietnamese fine-tune; fine-tune + WiSE-FT 0.75, read from the private
run repo with the Space secret `HF_TOKEN`), two scoring modes (paper 4 s; sliding 4 s windows, clips < 4 s scored
unpadded), tabs Demo / Kết quả thí nghiệm / Giới hạn / Giới thiệu. Text follows the stop-slop skill.
Deploy: `bash space/sync.sh` (copies the package into `space/nes2net/`), then
`HfApi().upload_folder(repo_id=<space>, repo_type='space', folder_path='space', ignore_patterns=['sync.sh','**/__pycache__/**','__pycache__/**'], delete_patterns=['nes2net/*.py'])`,
then delete `space/nes2net/` (it is not committed). Wait for `get_space_runtime().stage == 'RUNNING'`, then smoke-test
from Kaggle. Model choice in the UI comes from `MODELS` (models whose weights fail to load are hidden).

## 6. Keeping the report materials current

After any new result: `cd <repo> && HF_TOKEN=$(cat ~/.hf_token) python3 scripts/collect_results.py` (pulls HF
results into `report/results/raw/`, rewrites `summary.json`, bumps `report/manifest.json` and prepends a CHANGELOG
entry when tracked artifacts change). Then add a human `- Note:` line under the newest CHANGELOG version saying what
changed and what the report agent must regenerate, update `report/FINDINGS.md`, commit, push. `summary.json` keys:
`vi_track` (round 1), `vi_track2` (round 2), `quick_exp`, `english`, `english_epoch75`, `ablation`, `layers`.

## 7. Round 2 (29/11 15:40-18:20 UTC): FINISHED, nothing is running now

All vast boxes below are destroyed; Kaggle v0c deleted (never got a GPU). Results: FINDINGS.md section 7.
Credit left $1.40 (ask Hieu to top up before new vast work). The table below is kept as a record.

Design (see `vi_track2.py`): fine-tune the released checkpoint 3 epochs on VSASV; variants **V0** (baseline),
**V3** (+ TTS spoofs: FLEURS-vi train sentences by mms and edge_f, with the FLEURS recordings as bona fide), **V4** (V3
+ codec augmentation), **V5** (V3 + XLS-R layers 0-11 frozen), **V6** (V3 + 3000 ASVspoof19 train files),
**V3noVC / V3noADV** (P2: leave one attack type out of train), **V0c** (frozen XLS-R + back-end BN in eval mode,
debug of the suspect round-1 V0b). Every run scores WiSE-FT alphas 0.5/0.6/0.75/0.9/1.0; the alpha and the decision
threshold are chosen on dev (mean of VSASV-dev and TTS-dev pooled EER). Test sets: `vsasv_test`, `tts_vi` (seen mms,
edge_f; unseen gtts, edge_m), `tts_en` (FLEURS-en bona vs gtts_en, edge_en: all unseen, the demo failure),
`itw_subset`.

| Box (vast id) | Jobs, in order | Log |
| --- | --- | --- |
| A 63192868 | build_tts (uploads `vi_tts2/tts2.tar`), V3 s0 --export, V0 s0, V4 s0 --export | `A_vitrack.log` |
| B 63193052 | V3 s1, V5 s0 --export | `B_vitrack.log` |
| C 63193054 | V3 s2, V6 s0 --export | `C_vitrack.log` |
| D 63193056 | V0 s1, V4 s1, V5 s2 | `D_vitrack.log` |
| E 63193059 | V0 s2, V5 s1, V6 s2 | `E_vitrack.log` |
| F 63193061 | V6 s1, V4 s2 | `F_vitrack.log` |
| G 63195914 | V3noVC s0 (P2, moved from Kaggle 16:40) | `G_vitrack.log` |
| H 63195917 | V3noADV s0 (P2) | `H_vitrack.log` |
| Kaggle `hieutrinh123/nes2net-vitrack2-v0c` | V0c s0 | `kaggle_v0c.log` |

Boxes B-F and the Kaggle kernels wait for `vi_tts2/tts2.tar`. Each box writes `== VITRACK2 DONE` at the end:
**destroy it then** (`vast_launch.py destroy <id>`). Monitor with `bash scripts/ops/monitor_round2.sh` (prints logs,
per-run chosen alpha + test EERs, credit, Kaggle status). Expected: tar ~16:45 UTC, V3 + V0 x 3 seeds ~17:40 UTC,
everything ~18:30 UTC. Budget ~$3 for round 2.

If something breaks: fix `vi_track2.py`, run `python3 -m pytest -q tests/test_vi_track2.py`, push, update the
`REPO_REF` of only the affected box, destroy and relaunch it with its onstart copy (copies are made from
`scripts/vast_vitrack2.sh` with the `export JOBS=...` line; recreate them the same way if missing).

## 8. Next steps (agreed with Hieu)

1. When round 2 finishes: collect, write FINDINGS section 7 (table per variant: mean over 3 seeds of the dev-chosen
   alpha, plus alpha 1.0 and 0.75 for comparison; seen vs unseen TTS; English TTS; replay; ITW), CHANGELOG note,
   message Hieu.
2. Pick the best variant (dev-chosen alpha; weigh VSASV, unseen TTS, tts_en, ITW; replay has only 120 trials),
   run seeds 3 and 4 for it (5 seeds, report mean and std).
3. Export its weights (`--export` writes `demo_weights/<tag>_a<alpha>.fp16.pth` + `<tag>_export.json` with the dev
   threshold), add it to `space/app.py` `MODELS` with its threshold as default, redeploy, smoke-test (include
   English gTTS), update the Space results tab with round-2 numbers.
4. Open items: a several-hundred-clip English gTTS probe (the demo failure is 2 clips so far); V0b/V0c explanation.

## 9. Change log of this file

- 2026-11-29 16:20 UTC: created (round 2 running on 6 vast boxes + 2 Kaggle kernels).
- 2026-11-29 16:25 UTC: section 1b, credentials and how to request them from Hieu.
- 2026-11-29 18:20 UTC: round 2 complete (V4 s0 in), box A destroyed, no instances left, Kaggle v0c deleted; FINDINGS section 7 final and verified. Credit $1.40.
- 2026-11-29 18:15 UTC: round 2 final except V4 s0 (box A finishing; destroy it on DONE). Best = V6. Space redeployed with V6 (demo_weights/V6_s0_a0.9.fp16.pth, threshold 3.85); smoke test OK (English gTTS now spoof). Boxes B-H destroyed. Credit ~$1.5. Hieu: no extra seeds for now; next = report + demo.
- 2026-11-29 17:48 UTC: V0 and V3 have 3 seeds; FINDINGS section 7 draft written; shortcut check done (V3 is NOT a FLEURS-channel shortcut: VIVOS/VSASV bona vs TTS EER 0.28/0.29). Boxes B, C destroyed; left A (V4 s0), D (V4 s1 -> V5 s2), E (V6 s2), F (V4 s2, finishing). Credit $1.94. Seed-mean table: `python scripts/vi2_table.py`.
- 2026-11-29 17:20 UTC: first round-2 results (V3 x3, V0 s1/s2, P2, V6 s1): V3 drives Vietnamese TTS EER (seen AND unseen) to ~0 and English TTS from 14-39 to 4-16, VSASV ~7 unchanged, but ITW worse (10-14 vs 6-9). Suspected shortcut (FLEURS recording channel = bona fide): check running on Kaggle `hieutrinh123/nes2net-shortcut` (`quick_exp shortcut`, result `runB3_quick/shortcut.json`: VIVOS/VSASV/ITW bona vs the Vietnamese TTS). G, H destroyed. Kaggle v0c still queued after 1.7 h.
- 2026-11-29 16:40 UTC: P2 moved from Kaggle to vast boxes G/H (Hieu wants all report numbers by ~18:15 UTC); Kaggle p2 kernel deleted.
- 2026-11-29 16:35 UTC: credit guard added (section 1).
- 2026-11-29 16:28 UTC: TTS build finished on box A (vi_train mms 1000 + edge_f 1000; vi_dev 149 sentences; vi_test 347 x mms/edge_f/gtts/edge_m; en_test 300 x gtts_en/edge_en); tar uploading. Credit $4.39.
