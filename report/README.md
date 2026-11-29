# Report materials (Nes2Net reproduction, runB3)

Kept up to date while the evaluation jobs run.

- `PROCESS.md` — the process report (timeline, diagnosis, decisions, results so far), in Vietnamese
- `ieee/report.tex` + `ieee/IEEEtran.cls` — the paper draft (IEEE conference); red "TBD" = pending numbers.
  Build: `cd report/ieee && latexmk -pdf report.tex`; `ieee/report.pdf` = last build
- `results/` — raw result JSON copied from the HF run repo `trinhphamtrunghieu/nes2net-runs`
  (`history_runB2/3.json`, `runB3_avg_*.json`, `vi_probe_*.json`, `NOTES_run_repo.md`)
