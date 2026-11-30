"""Mean (std) over seeds of the round-2 runs, from report/results/summary.json (vi_track2)."""
import json, statistics as st, sys
S = json.load(open('report/results/summary.json'))['vi_track2']['runs']
COLS = [('vsasv', 'vsasv_test', 'pooled'), ('replay', 'vsasv_test', 'replay'), ('vi_seen', 'tts_vi', 'seen'),
        ('vi_unseen', 'tts_vi', 'unseen'), ('en', 'tts_en', 'pooled'), ('itw', 'itw_subset', 'pooled')]
def get(r, al):
    T = r['chosen']['test'] if al == 'dev' else r['test'].get(al)
    return None if T is None else [T[s][g]['eer'] for _, s, g in COLS]
def table(al):
    var = {}
    for k, r in S.items():
        v = get(r, al) if (al != 'dev' or r.get('chosen')) else None
        if v: var.setdefault(r['variant'], []).append((r['seed'], v, (r.get('chosen') or {}).get('alpha')))
    out = {}
    for name, rows in sorted(var.items()):
        cols = list(zip(*[v for _, v, _ in rows]))
        out[name] = {'n_seeds': len(rows), 'seeds': sorted(s for s, _, _ in rows),
                     'alphas': [a for _, _, a in rows] if al == 'dev' else None,
                     **{c[0]: {'mean': round(st.mean(x), 2), 'std': round(st.pstdev(x), 2) if len(x) > 1 else 0.0}
                        for c, x in zip(COLS, cols)}}
    return out
res = {al: table(al) for al in ('1.0', '0.75', 'dev')}
json.dump(res, open('report/results/vi_track2_table.json', 'w'), indent=1)
for al, t in res.items():
    print('== alpha', al)
    for name, r in t.items():
        print(f"{name:8s} n={r['n_seeds']} " + ' '.join(f"{c[0]} {r[c[0]]['mean']:.2f}±{r[c[0]]['std']:.2f}" for c in COLS) + (f" alphas {r['alphas']}" if r['alphas'] else ''))
