# Report materials (Nes2Net reproduction, runB3)

Kept up to date while the evaluation jobs run. **A report-writing agent starts with `AGENT_GUIDE.md`.**

- `AGENT_GUIDE.md` — where results are, what each number means, the update loop, caveats to keep
- `results/summary.json` — every number the report cites, with status (pending / partial / done)
- `results/raw/` — verbatim copies of the result files from the HF run repo `trinhphamtrunghieu/nes2net-runs`
- `manifest.json` + `CHANGELOG.md` — version of the results and what changed per version
- `VI_PLAN.md` — the agreed Vietnamese track (protocols P0-P3, variants V0-V4, status)
- `PROCESS.md` — the process report (timeline, diagnosis, decisions, results so far), in Vietnamese
- `ieee/report.tex` + `ieee/IEEEtran.cls` — the paper draft (IEEE conference), first line = manifest version it was built from;
  red "TBD" = pending numbers. Build: `cd report/ieee && latexmk -pdf report.tex`; `ieee/report.pdf` = last build

Refresh results: `HF_TOKEN=... python scripts/collect_results.py` (or `--offline` to rebuild `summary.json` from `raw/`).
