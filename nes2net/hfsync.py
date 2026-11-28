"""Keep a training run directory in a (private) Hugging Face repo so any machine can resume it.

* ``hf_token()``   finds a token: env HF_TOKEN, Kaggle secret, Colab secret, or a token file.
* ``pull(...)``    downloads ``<subdir>/*`` into the run directory when it has no last_state.pth yet.
* ``HubSync``      uploads the run directory in a background thread (checkpoints, history, logs),
                   deletes pruned epoch_*.pth from the repo, and squashes history so old LFS
                   versions do not pile up. ``request()`` is cheap; ``close()`` flushes.
"""
from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
import time

log = logging.getLogger('nes2net.hfsync')

PATTERNS = ['*.pth', '*.json', '*.jsonl', '*.log']
TOKEN_FILES = ('/content/.hf_token', '/kaggle/working/.hf_token', os.path.expanduser('~/.hf_token'))


def hf_token() -> str | None:
    tok = os.environ.get('HF_TOKEN')
    if tok:
        return tok
    try:                                                  # Kaggle: Add-ons -> Secrets -> HF_TOKEN
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret('HF_TOKEN')
        if tok:
            return tok
    except Exception:
        pass
    try:                                                  # Colab: key icon -> Secrets -> HF_TOKEN
        from google.colab import userdata
        tok = userdata.get('HF_TOKEN')
        if tok:
            return tok
    except Exception:
        pass
    for f in TOKEN_FILES:
        if os.path.exists(f):
            tok = open(f).read().strip()
            if tok:
                return tok
    return None


def pull(repo: str, subdir: str, out: str, token: str) -> bool:
    """Download repo:<subdir>/* into ``out`` unless ``out`` already holds a resumable state."""
    if os.path.exists(os.path.join(out, 'last_state.pth')):
        return False
    from huggingface_hub import HfApi, snapshot_download
    files = [f for f in HfApi(token=token).list_repo_files(repo) if f.startswith(subdir + '/')]
    if not any(f.endswith('/last_state.pth') for f in files):
        log.info('no %s/last_state.pth in %s: starting fresh', subdir, repo)
        return False
    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(out))) as tmp:
        snapshot_download(repo, allow_patterns=[f'{subdir}/{p}' for p in PATTERNS], local_dir=tmp, token=token)
        src = os.path.join(tmp, subdir)
        for f in os.listdir(src):
            if os.path.isfile(os.path.join(src, f)):
                shutil.move(os.path.join(src, f), os.path.join(out, f))
    log.info('pulled %s/%s -> %s (%s)', repo, subdir, out, ', '.join(sorted(os.listdir(out))))
    return True


class HubSync:
    """Upload ``out`` to ``repo:<subdir>`` at most every ``min_interval`` s, off the training thread."""

    def __init__(self, repo: str, subdir: str, out: str, token: str, min_interval: float = 600):
        from huggingface_hub import HfApi
        self.api, self.repo, self.subdir, self.out = HfApi(token=token), repo, subdir, out
        self.min_interval, self.last = min_interval, 0.0
        self._dirty, self._stop = threading.Event(), threading.Event()
        self._lock = threading.Lock()
        self._t = threading.Thread(target=self._loop, daemon=True, name='hub-sync')
        self._t.start()

    def request(self, *_, **__):
        self._dirty.set()

    def _loop(self):
        while not self._stop.is_set():
            self._dirty.wait(timeout=30)
            if self._stop.is_set():
                break
            if self._dirty.is_set() and time.time() - self.last >= self.min_interval:
                self.sync()
            else:
                self._stop.wait(30)                       # dirty but too soon: do not spin

    def sync(self):
        with self._lock:
            self._dirty.clear()
            t0 = time.time()
            try:
                self.api.upload_folder(repo_id=self.repo, folder_path=self.out, path_in_repo=self.subdir,
                                       allow_patterns=PATTERNS, delete_patterns=['epoch_*.pth'],
                                       commit_message='sync run state')
                try:
                    self.api.super_squash_history(repo_id=self.repo)
                except Exception as e:                    # squashing is only housekeeping
                    log.warning('super_squash_history failed: %s', e)
                log.info('synced %s -> %s/%s in %.0f s', self.out, self.repo, self.subdir, time.time() - t0)
            except Exception as e:
                self._dirty.set()                         # retry on the next round
                log.warning('hub sync failed (will retry): %s', e)
            self.last = time.time()

    def close(self):
        self._stop.set(); self._dirty.set()
        self._t.join(timeout=5)
        self.sync()
