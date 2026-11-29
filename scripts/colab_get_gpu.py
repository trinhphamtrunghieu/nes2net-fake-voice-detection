#!/usr/bin/env python3
"""Keep asking the Colab API for a GPU runtime until one is assigned.

Colab often answers FAILED_PRECONDITION (no capacity right now) or RESOURCE_EXHAUSTED (rate limit)
when a GPU is requested. This script retries with exponential backoff + jitter, walking through the
accelerators in priority order (default: L4, then A100), and stops as soon as one runtime is
assigned. The runtime then shows up in the Colab MCP tools (list_runtimes) for the same account.

Setup (once):
    pip install google-auth requests
    gcloud auth application-default login \
        --scopes=https://www.googleapis.com/auth/colaboratory,https://www.googleapis.com/auth/cloud-platform
    gcloud auth application-default set-quota-project PROJECT_ID

Log in with the SAME Google account as the Colab MCP connector, otherwise the runtime is created
for another account and Claude cannot see it.

Usage:
    python scripts/colab_get_gpu.py                       # L4, then A100; give up after 6 h
    python scripts/colab_get_gpu.py --accel L4 A100 T4 --max-hours 2
    python scripts/colab_get_gpu.py --dry-run             # only list eligible specs / runtimes
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import uuid

import google.auth
import google.auth.transport.requests
import requests

API = 'https://colaboratory.googleapis.com'
SCOPES = ['https://www.googleapis.com/auth/colaboratory', 'https://www.googleapis.com/auth/cloud-platform']
RETRY_STATUS = {'FAILED_PRECONDITION', 'RESOURCE_EXHAUSTED', 'UNAVAILABLE', 'DEADLINE_EXCEEDED', 'ABORTED', 'INTERNAL'}


def log(msg: str):
    print(time.strftime('%H:%M:%S'), msg, flush=True)


class Colab:
    def __init__(self, project: str | None):
        self.creds, adc_project = google.auth.default(scopes=SCOPES)
        self.project = project or adc_project
        self.s = requests.Session()

    def _headers(self):
        if not self.creds.valid:
            self.creds.refresh(google.auth.transport.requests.Request())
        h = {'Authorization': f'Bearer {self.creds.token}', 'Content-Type': 'application/json'}
        if self.project:
            h['x-goog-user-project'] = self.project
        return h

    def call(self, method: str, path: str, **kw):
        """Returns (status_name_or_OK, json)."""
        r = self.s.request(method, API + path, headers=self._headers(), timeout=120, **kw)
        try:
            body = r.json()
        except ValueError:
            body = {'raw': r.text[:500]}
        if r.ok:
            return 'OK', body
        err = body.get('error', {}) if isinstance(body, dict) else {}
        return err.get('status') or f'HTTP_{r.status_code}', body

    def wait_operation(self, op: dict, max_s: int = 1800) -> tuple[str, dict]:
        """create may return a long-running Operation; wait for it."""
        t0, name = time.time(), op['name']
        while not op.get('done'):
            if time.time() - t0 > max_s:
                return 'DEADLINE_EXCEEDED', op
            time.sleep(10)
            st, new = self.call('GET', f'/v1/{name}')
            if st == 'OK':
                op = new
        if 'error' in op:
            code = op['error'].get('code')
            names = {9: 'FAILED_PRECONDITION', 8: 'RESOURCE_EXHAUSTED', 6: 'ALREADY_EXISTS', 4: 'DEADLINE_EXCEEDED', 14: 'UNAVAILABLE'}
            return names.get(code, f'CODE_{code}'), op
        return 'OK', op.get('response', op)


def spec_key(accel: str, shape: str):
    return {'variant': 'VARIANT_GPU' if accel not in ('NONE', 'CPU') else 'VARIANT_CPU',
            'accelerator': accel, 'shape': shape}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--accel', nargs='+', default=['L4', 'A100'], help='accelerators in priority order')
    p.add_argument('--shape', default='SHAPE_STANDARD', choices=['SHAPE_STANDARD', 'SHAPE_HIGHMEM'])
    p.add_argument('--runtime-id', default='nes2net-gpu')
    p.add_argument('--project', default=None, help='quota project (default: ADC quota project)')
    p.add_argument('--max-hours', type=float, default=6.0)
    p.add_argument('--base-wait', type=float, default=60, help='first wait in seconds')
    p.add_argument('--max-wait', type=float, default=600, help='longest wait between rounds in seconds')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()

    c = Colab(a.project)
    st, sub = c.call('GET', '/v1beta/subscription')
    log(f'subscription: {sub.get("tier", sub) if st == "OK" else st}')
    st, specs = c.call('GET', '/v1beta/runtimespecs')
    eligible = {(s['key']['accelerator'], s['key']['shape']) for s in specs.get('runtimeSpecs', []) if s.get('eligible')}
    log(f'eligible GPU specs: {sorted(x for x in eligible if x[0] != "NONE")}')
    wanted = [x for x in a.accel if (x, a.shape) in eligible]
    if not wanted:
        sys.exit(f'none of {a.accel} with {a.shape} is eligible for this account')

    st, rts = c.call('GET', '/v1beta/runtimes')
    existing = [r for r in rts.get('runtimes', []) if r.get('runtimeSpec', {}).get('variant') == 'VARIANT_GPU']
    if existing:
        log(f'GPU runtime already assigned: {existing[0]["name"]} ({existing[0]["runtimeSpec"]["accelerator"]})')
        return
    if a.dry_run:
        log(f'dry run: would request {wanted} as runtimes/{a.runtime_id}')
        return

    deadline, rnd = time.time() + a.max_hours * 3600, 0
    while time.time() < deadline:
        rnd += 1
        for accel in wanted:
            body = {'runtimeSpec': spec_key(accel, a.shape)}
            params = {'runtimeId': a.runtime_id, 'requestId': str(uuid.uuid4())}
            st, res = c.call('POST', '/v1beta/runtimes', params=params, data=json.dumps(body))
            if st == 'OK' and isinstance(res, dict) and res.get('name', '').startswith('operations/'):
                st, res = c.wait_operation(res)
            if st in ('OK', 'ALREADY_EXISTS'):
                st2, rt = c.call('GET', f'/v1beta/runtimes/{a.runtime_id}')
                acc = rt.get('runtimeSpec', {}).get('accelerator', accel) if st2 == 'OK' else accel
                log(f'ASSIGNED runtimes/{a.runtime_id} ({acc}) after {rnd} round(s)')
                return
            msg = res.get('error', {}).get('message', '') if isinstance(res, dict) else ''
            log(f'round {rnd}: {accel} -> {st} {msg[:120]}')
            if st not in RETRY_STATUS:
                sys.exit(f'non-retryable error {st}: {json.dumps(res)[:500]}')
        wait = min(a.max_wait, a.base_wait * 2 ** min(rnd - 1, 6)) * random.uniform(0.8, 1.2)
        log(f'no GPU yet, next round in {wait / 60:.1f} min')
        time.sleep(wait)
    sys.exit(f'gave up after {a.max_hours} h')


if __name__ == '__main__':
    main()
