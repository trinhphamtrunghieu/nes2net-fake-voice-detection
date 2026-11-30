#!/usr/bin/env python3
"""Pull every result of the Nes2Net reproduction from the HF run repo into report/results/, extract the
numbers the report uses into report/results/summary.json, and record what changed.

    HF_TOKEN=... python scripts/collect_results.py            # refresh (needs read access to the run repo)
    python scripts/collect_results.py --offline               # rebuild summary.json from report/results/raw only

Outputs (all under report/):
  results/raw/<hf path>       verbatim copies of the result files (json / csv / log tails)
  results/summary.json        every number the report cites, with its status (pending / partial / done)
  manifest.json               version + sha256 + status of each artifact; version bumps when anything changes
  CHANGELOG.md                one entry per version: what changed and which report parts to regenerate
See report/AGENT_GUIDE.md for how a report-writing agent uses these.
"""
from __future__ import annotations

import argparse
import csv
import glob
import datetime as dt
import hashlib
import json
import os
import re
import statistics as st

REPO = 'trinhphamtrunghieu/nes2net-runs'
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'report')
RAW = os.path.join(ROOT, 'results', 'raw')

# artifact -> (path in the HF run repo, report parts it feeds)
ARTIFACTS = {
    'history_runB2': ('runB2/history.json', ['Fig. dev EER', 'Training section']),
    'history_runB3': ('runB3/history.json', ['Fig. dev EER', 'Training section']),
    'english_avg': ('runB3_eval/partB_results.json', ['Table I (LA19, ITW 4s, DF10)', 'Abstract']),
    'english_full': ('runB3_eval/partA_full_results_runB3.json', ['Table I (ITW full, DF all, LA21)', 'Abstract']),
    'english_full_partial': ('runB3_eval/partA_full_results.json', ['Table I (in progress)']),
    'vi_probe_runB3': ('runB3_eval/partVI_results_runB3.json', ['Table II (Vietnamese probe)']),
    'vi_probe_official': ('runB3_eval/partVI_results_official.json', ['Table II (Vietnamese probe)']),
    'ablation': ('runB3_eval/partC_ablation.csv', ['Section V (ablation grid)']),
    'layers': ('runB3_eval/partC_layers.csv', ['Section V (SSL layer study)']),
    'vi_bench': ('runB3_vi/results.json', ['Table III (multi-system Vietnamese)', 'VSASV paragraph', 'Fine-tune paragraph']),
    'itw_diag': ('runB3_itwdiag/results.json', ['ITW analysis (checkpoints, BatchNorm variants, long utterances)']),
    'vi_bench_v2': ('runB3_vi2/results.json', ['Table III (multi-system Vietnamese)', 'VSASV paragraph', 'Fine-tune paragraph']),
    'log_vi2': ('runB3_vi2/vi2.log', ['job status']),
    'log_itw': ('runB3_itwdiag/itw.log', ['job status']),
    'official_full': ('official_eval/partA_full_results_official.json', ['Table I (released checkpoint column: ITW full, DF all)']),
    'log_official': ('official_eval_logs/official.log', ['job status']),
    'log_vitrack': ('runB3_vitrack_logs/vitrack.log', ['job status']),
    'log_eval': ('runB3_eval_logs/eval_stdout.log', ['job status']),
    'log_vi': ('runB3_vi_logs/vi_stdout.log', ['job status']),
    'notes': ('NOTES.md', ['Reproducibility', 'Limitations']),
}
EVAL_STEPS = ['english_avg', 'vi_probe', 'vi_probe', 'english_full', 'ablation', 'layers']
VI_STEPS = ['avg_rebuild', 'synth', 'vixtts', 'vi_bench_zero_shot', 'vi_bench_finetune']


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16] if os.path.exists(p) else None


def pull_dir(prefix):
    from huggingface_hub import HfApi, hf_hub_download
    tok = os.environ.get('HF_TOKEN')
    for f in HfApi(token=tok).list_repo_files(REPO):
        if f.startswith(prefix) and f.endswith('.json'):
            p = hf_hub_download(REPO, f, token=tok, force_download=True)
            dst = os.path.join(RAW, f); os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, 'wb').write(open(p, 'rb').read())


def pull():
    from huggingface_hub import HfApi, hf_hub_download
    tok = os.environ.get('HF_TOKEN')
    files = set(HfApi(token=tok).list_repo_files(REPO))
    for name, (path, _) in ARTIFACTS.items():
        if path in files:
            p = hf_hub_download(REPO, path, token=tok, force_download=True)
            dst = os.path.join(RAW, path); os.makedirs(os.path.dirname(dst), exist_ok=True)
            data = open(p, 'rb').read()
            if path.endswith('.log'):                       # keep only the step markers and result lines
                keep = [l for l in data.decode('utf-8', 'replace').splitlines()
                        if l.startswith('=====') or 'EER' in l or 'DONE' in l or 'Error' in l or 'averaged' in l
                        or 'shard' in l or 'vi_bench' in l or 'unavailable' in l or 'utt_type' in l]
                data = '\n'.join(keep).encode()
            open(dst, 'wb').write(data)


def load(name):
    p = os.path.join(RAW, ARTIFACTS[name][0])
    if not os.path.exists(p):
        return None
    if p.endswith('.json'):
        return json.load(open(p))
    if p.endswith('.csv'):
        return list(csv.DictReader(open(p)))
    return open(p).read()


def steps_done(log):
    return 0 if not log else log.count('===== exit 0')


def r2(x):
    return None if x is None else round(float(x), 3)


def summarize():
    S = {'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='minutes')}
    ev_log, vi_log = load('log_eval') or '', load('log_vi') or ''
    ne, nv = steps_done(ev_log), steps_done(vi_log)
    S['jobs'] = {
        'eval': {'steps': ['avg+LA19/ITW4s/DF10', 'VI probe ours', 'VI probe official', 'ITW full/DF all/LA21',
                           'ablation grid', 'layer study'], 'steps_finished': ne, 'all_done': 'EVAL ALL DONE' in ev_log,
                 'failed_steps': len(re.findall(r'===== exit [1-9]', ev_log))},
        'vi': {'steps': VI_STEPS, 'steps_finished': nv, 'all_done': 'VI ALL DONE' in vi_log,
               'failed_steps': len(re.findall(r'===== exit [1-9]', vi_log))}}

    # training
    h = load('history_runB3') or []
    valid = [x for x in h if x['epoch'] not in (24, 25)]
    S['training'] = {
        'status': 'done' if h and h[-1]['epoch'] == 50 else ('partial' if h else 'pending'),
        'epochs': h[-1]['epoch'] if h else 0,
        'invalid_epochs': [24, 25], 'invalid_reason': 'stale BatchNorm running stats (fixed by recalibration, commit 5587cc7)',
        'best_dev_loss': min(((x['val_loss_wo_aug'], x['epoch']) for x in valid), default=None),
        'dev_eer_last': r2(h[-1]['val_eer_wo_aug']) if h else None,
        'dev_eer_by_epoch': {x['epoch']: r2(x['val_eer_wo_aug']) for x in h}}

    # English benchmarks
    b = load('english_avg')
    eng = {'status': 'done' if b else 'pending', 'model': 'runB3 avg.pth', 'reference': {
        'first_eval': {'LA19 eval': 0.67, 'ITW 4s': 20.74, 'DF21 10 shards': 7.27},
        'released_ckpt': {'LA19 eval': 0.13, 'ITW 4s': 8.48},
        'paper': {'ITW full utt': 5.52, 'DF21 all shards': 1.65}}}
    if b:
        eng['averaged_epochs'] = b.get('averaged_epochs')
        for k, name in (('ASVspoof2019 LA eval', 'LA19 eval'), ('ITW', 'ITW 4s'), ('DF eval-phase 10 shards', 'DF21 10 shards')):
            if k in b:
                eng[name] = {'eer': r2(b[k]['eer']), 'minDCF': r2(b[k].get('minDCF')), 'n': b[k]['n'],
                             'per_attack_eer': {a: r2(v) for a, v in (b[k].get('per_attack_eer') or {}).items()}}
    full = load('english_full'); part = full is None
    full = full or load('english_full_partial') or {}
    for k, name in (('In-the-Wild (full utt)', 'ITW full utt'), ('ASVspoof2021 DF', 'DF21 all shards'), ('ASVspoof2021 LA', 'LA21')):
        if k in full:
            r = full[k]
            # a dataset key is written to the results file only after that dataset is fully scored
            eng[name] = {'status': 'done',
                         'eer_all_trials': r2(r.get('all_trials', {}).get('eer')),
                         'eer_eval_phase': r2(r.get('phase_eval', {}).get('eer')),
                         'breakdown_eer': {a: r2(v) for a, v in (r.get('phase_eval_breakdown_eer') or {}).items()}}
        else:
            eng[name] = {'status': 'pending'}
    of = load('official_full') or {}
    eng['released_ckpt_full'] = {name: ({'status': 'done', 'eer_all_trials': r2(of[k].get('all_trials', {}).get('eer')),
                                         'eer_eval_phase': r2(of[k].get('phase_eval', {}).get('eer'))} if k in of else {'status': 'pending'})
                                 for k, name in (('In-the-Wild (full utt)', 'ITW full utt'), ('ASVspoof2021 DF', 'DF21 all shards'))}
    S['english'] = eng

    # Vietnamese probe (FLEURS vs MMS-TTS)
    vp = {}
    for model, key in (('runB3', 'vi_probe_runB3'), ('released', 'vi_probe_official')):
        d = load(key)
        vp[model] = {t: {'eer': r2(v['eer']), 'n': v['n']} for t, v in d.items()} if d else 'pending'
    S['vi_probe'] = vp

    # ablation grid + layers (mean +- std over seeds)
    def agg(rows, keys, cols):
        out = {}
        for r in rows:
            out.setdefault(tuple(r[k] for k in keys), []).append(r)
        res = []
        for k, rs in out.items():
            e = {kk: v for kk, v in zip(keys, k)}; e['n_seeds'] = len(rs)
            for c in cols:
                xs = [float(r[c]) for r in rs if r.get(c) not in (None, '')]
                if xs:
                    e[c] = {'mean': r2(st.mean(xs)), 'std': r2(st.pstdev(xs) if len(xs) > 1 else 0.0)}
            res.append(e)
        return res
    ab = load('ablation')
    if ab:
        cols = [c for c in ab[0] if c.endswith('_eer')]
        S['ablation'] = {'status': 'done' if ne >= 5 else 'partial', 'columns': cols,
                         'column_meaning': {'dev_eer': 'LA19 dev subset (2000)', 'asv19_test_n4000_eer': 'LA19 eval subset (4000)',
                                            'hfbench_InTheWild_n4000_eer': 'ITW subset (4000), 4 s'},
                         'rows': agg(ab, ['group', 'cfg'], cols)}
    else:
        S['ablation'] = {'status': 'pending'}
    ly = load('layers')
    S['layers'] = {'status': 'done', 'rows': agg(ly, ['layers'], ['dev_eer', 'itw_eer'])} if ly else {'status': 'pending'}

    # multi-system Vietnamese study
    # v2 (rerun: + VSASV; viXTTS and VIVOS could not run on the box) supersedes v1 once present
    vb2, vb = load('vi_bench_v2'), load('vi_bench')
    vi2_log = load('log_vi2') or ''
    if vb2:
        S['vi_bench'] = {'status': 'done' if 'VI2 ALL DONE' in vi2_log else 'partial', 'run': 'v2 (vast rerun)', **vb2}
        if vb:
            S['vi_bench_v1'] = {'status': 'done' if 'VI ALL DONE' in vi_log else 'partial', 'run': 'v1 (vast, superseded)', **vb}
    elif vb:
        S['vi_bench'] = {'status': 'done' if 'VI ALL DONE' in vi_log else 'partial', 'run': 'v1 (vast)', **vb}
    else:
        S['vi_bench'] = {'status': 'pending'}
    d = load('itw_diag')
    S['itw_diag'] = ({'status': 'partial', **d} if d else {'status': 'pending'})
    S['itw_diag']['note'] = ('adabn_ITW_unlabeled_DIAGNOSTIC uses unlabeled ITW audio for BatchNorm statistics (transductive): '
                             'diagnostic only, never a reportable ITW result')
    # runB3 stopped at epoch 75 (Hieu, 29/11): averaged best-3 epochs, BN recalibrated
    e75 = {}
    for f in sorted(glob.glob(os.path.join(RAW, 'runB3_eval75', '*.json'))):
        r = json.load(open(f)); e75['averaged_epochs'] = r.get('averaged_epochs')
        for k, v in r.items():
            if isinstance(v, dict) and 'eer' in v:
                e75[k] = {'eer': r2(v['eer']), 'minDCF': r2(v.get('minDCF')), 'n': v.get('n')}
    S['english_epoch75'] = {'status': 'done' if len(e75) >= 5 else ('partial' if e75 else 'pending'), **e75,
                            'note': 'same evaluation as english (epoch 50) but for the epoch-75 average; answers whether '
                                    'longer training closes the gap to the paper'}
    # Vietnamese track (VI_PLAN.md): one json per run, P0 zero-shot + V0/V1/V2 x seeds
    vt = {}
    for f in sorted(glob.glob(os.path.join(RAW, 'runB3_vitrack', '*.json'))):
        r = json.load(open(f)); name = os.path.basename(f)[:-5]
        vt[name] = {'variant': r['variant'], 'seed': r.get('seed'), 'cfg': r.get('cfg'), 'n': r.get('n'),
                    'train_min': r.get('train_min'), 'epochs': r.get('epochs', 3),
                    'eval': {s: {k: (round(v['eer'], 3) if isinstance(v, dict) and 'eer' in v else v)
                                 for k, v in e.items()} for s, e in r['eval'].items()}}
    S['vi_track'] = {'status': 'partial' if vt else 'pending', 'runs': vt,
                     'note': 'init = released checkpoint; vsasv_test is speaker-disjoint from train/dev; tts_* = '
                             'cross-source probe (P3); itw_subset = English forgetting check; '
                             '<V>_e10_s<seed> = same variant fine-tuned 10 epochs instead of 3'}
    v2 = {}
    for f in sorted(glob.glob(os.path.join(RAW, 'runB3_vitrack2', '*.json'))):
        r = json.load(open(f))
        v2[os.path.basename(f)[:-5]] = {k: r.get(k) for k in ('variant', 'seed', 'cfg', 'lr', 'n_train', 'n_trainable',
                                                              'train_min', 'chosen', 'dev', 'test')}
    S['vi_track2'] = {'status': 'partial' if v2 else 'pending', 'runs': v2,
                      'note': 'round 2 (vi_track2.py docstring): test[alpha][set][group] = {eer, thr, n_bona, n_spoof}; '
                              'chosen = alpha picked on dev (mean of VSASV-dev and TTS-dev pooled EER) + dev threshold'}
    qx = {}
    for f in sorted(glob.glob(os.path.join(RAW, 'runB3_quick', '*.json'))):
        qx[os.path.basename(f)[:-5]] = json.load(open(f))
    S['quick_exp'] = {'status': 'partial' if qx else 'pending', 'runs': qx,
                      'note': 'cont = released ckpt continued on LA19 with our pipeline, ITW@4000 4 s EER per epoch '
                              '(degrades -> our loop hurts generalisation); crops = long-utterance scoring modes on '
                              'an ITW 3000 subset by duration bucket'}
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--offline', action='store_true')
    a = ap.parse_args()
    if not a.offline:
        pull(); pull_dir('runB3_vitrack/'); pull_dir('runB3_eval75/'); pull_dir('runB3_quick/'); pull_dir('runB3_vitrack2/')
    S = summarize()
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    json.dump(S, open(os.path.join(ROOT, 'results', 'summary.json'), 'w'), indent=1, ensure_ascii=False)

    mp = os.path.join(ROOT, 'manifest.json')
    old = json.load(open(mp)) if os.path.exists(mp) else {'version': 0, 'artifacts': {}}
    fs = [S['english'][k]['status'] for k in ('ITW full utt', 'DF21 all shards', 'LA21')]
    status = {'english_avg': S['english']['status'],
              'english_full': 'done' if all(x == 'done' for x in fs) else ('partial' if 'done' in fs else 'pending'),
              'english_full_partial': 'done' if all(x == 'done' for x in fs) else ('partial' if 'done' in fs else 'pending'),
              'ablation': S['ablation']['status'], 'layers': S['layers']['status'], 'vi_bench': S.get('vi_bench_v1', S['vi_bench'])['status'], 'vi_bench_v2': S['vi_bench']['status'] if S['vi_bench'].get('run', '').startswith('v2') else 'pending',
              'training': S['training']['status']}
    arts = {}
    for name, (path, feeds) in ARTIFACTS.items():
        arts[name] = {'hf_path': path, 'local': os.path.relpath(os.path.join(RAW, path), os.path.join(ROOT, '..')),
                      'sha256_16': sha(os.path.join(RAW, path)), 'feeds': feeds, 'status': status.get(name)}
    changed = [n for n in arts if (old['artifacts'].get(n, {}).get('sha256_16'), old['artifacts'].get(n, {}).get('status'))
               != (arts[n]['sha256_16'], arts[n]['status']) and not n.startswith('log_')]
    ver = old['version'] + (1 if changed else 0)
    json.dump({'version': ver, 'updated_at': S['generated_at'], 'jobs': S['jobs'], 'artifacts': arts},
              open(mp, 'w'), indent=1)
    if changed:
        cl = os.path.join(ROOT, 'CHANGELOG.md')
        prev = open(cl).read() if os.path.exists(cl) else '# Results changelog\n\nNewest first. One entry per manifest version.\n'
        head, _, rest = prev.partition('\n## ')
        parts = sorted({f for n in changed for f in arts[n]['feeds']})
        entry = (f"## v{ver} · {S['generated_at']} (auto)\n\n"
                 + ''.join(f"- `{n}` ({arts[n]['hf_path']}): {('not available yet' if not arts[n]['sha256_16'] else 'new' if not old['artifacts'].get(n, {}).get('sha256_16') else 'updated')}"
                           f"{', status ' + str(arts[n]['status']) if arts[n]['status'] else ''}\n" for n in changed)
                 + f"- Regenerate: {', '.join(parts)}\n\n")
        open(cl, 'w').write(head.rstrip() + '\n\n' + entry + (('## ' + rest) if rest else ''))
    print(f'manifest v{ver}; changed: {changed or "nothing"}')


if __name__ == '__main__':
    main()
