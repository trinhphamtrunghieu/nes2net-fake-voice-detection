import os
import time

from nes2net import hfsync, run


def test_hf_token_env_then_file(monkeypatch, tmp_path):
    monkeypatch.setenv('HF_TOKEN', 'env-tok')
    assert hfsync.hf_token() == 'env-tok'
    monkeypatch.delenv('HF_TOKEN')
    f = tmp_path / 'tok'; f.write_text('file-tok\n')
    monkeypatch.setattr(hfsync, 'TOKEN_FILES', (str(f),))
    assert hfsync.hf_token() == 'file-tok'


def test_pull_skips_when_state_present(tmp_path):
    (tmp_path / 'last_state.pth').write_bytes(b'x')
    assert hfsync.pull('any/repo', 'runB2', str(tmp_path), 'tok') is False   # no network call


def test_hub_sync_throttles_and_flushes(monkeypatch, tmp_path):
    calls = []

    class FakeApi:
        def __init__(self, token=None): pass
        def upload_folder(self, **kw): calls.append(kw)
        def super_squash_history(self, **kw): pass

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, 'HfApi', FakeApi)
    s = hfsync.HubSync('u/r', 'runB2', str(tmp_path), 'tok', min_interval=3600)
    s.request(); time.sleep(0.3)
    s.request(); s.request(); time.sleep(0.3)        # throttled: still one upload
    assert len(calls) == 1 and calls[0]['delete_patterns'] == ['epoch_*.pth']
    s.close()                                        # close always flushes
    assert len(calls) == 2


def test_hub_sync_without_token(monkeypatch, tmp_path):
    import pytest
    monkeypatch.setattr(hfsync, 'hf_token', lambda: None)
    assert run._hub_sync({}, str(tmp_path)) is None               # no hub_repo: nothing to do
    with pytest.raises(RuntimeError, match='HF_TOKEN'):            # would silently restart from epoch 1
        run._hub_sync({'hub_repo': 'u/r'}, str(tmp_path))
    (tmp_path / 'last_state.pth').write_bytes(b'x')                # local state: resume, just no sync
    assert run._hub_sync({'hub_repo': 'u/r'}, str(tmp_path)) is None
