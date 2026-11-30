import numpy as np
import pytest


def _items():
    from nes2net.data import Item
    from nes2net.tts_probe import _wav_bytes
    rng = np.random.default_rng(0)
    its = []
    for i in range(20):
        x = (rng.standard_normal(16000) * 0.1).astype('float32')
        its.append(Item(f'k{i}', _wav_bytes(x), i % 2, {'attack': '-' if i % 2 else ('mms' if i % 4 == 0 else 'gtts')}))
    return its


def test_codec_augment_keeps_labels_and_length():
    from nes2net.data import load_audio
    from nes2net.vi_track2 import codec_augment
    its = _items()
    out = codec_augment(its, seed=0, frac=1.0)
    assert len(out) == len(its) and [o.label for o in out] == [i.label for i in its]
    assert sum(o.key.endswith('_codec') for o in out) >= 15
    assert all(abs(len(load_audio(o.source)) - 16000) <= 1 for o in out)


def test_summarize_groups():
    from nes2net.vi_track2 import summarize
    its = _items()
    sc = {it.key: (1.0 if it.label else -1.0) + (0.5 if it.meta['attack'] == 'gtts' else 0) for it in its}
    r = summarize(sc, its, {'pooled': None, 'mms': ('mms',), 'gtts': ('gtts',)})
    assert r['pooled']['eer'] == 0.0 and r['mms']['n_spoof'] + r['gtts']['n_spoof'] == r['pooled']['n_spoof']


def test_freeze_lower_and_bn_eval():
    torch = pytest.importorskip('torch')
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    from nes2net.frontend import XLSR_300M_CONFIG
    from nes2net.model import SSLNes2Net
    from nes2net.vi_track2 import freeze_lower, keep_bn_eval
    m = SSLNes2Net(pretrained_ssl=False)
    m.ssl_model.model = Wav2Vec2Model(Wav2Vec2Config(**dict(XLSR_300M_CONFIG, num_hidden_layers=4)))
    freeze_lower(m, 2)
    L = m.ssl_model.model.encoder.layers
    assert not any(p.requires_grad for p in L[1].parameters()) and all(p.requires_grad for p in L[2].parameters())
    assert all(p.requires_grad for p in m.Nested_Res2Net_TDNN.parameters())
    keep_bn_eval(m); m.train()
    bns = [x for x in m.Nested_Res2Net_TDNN.modules() if isinstance(x, torch.nn.modules.batchnorm._BatchNorm)]
    assert bns and not any(b.training for b in bns) and m.Nested_Res2Net_TDNN.training
