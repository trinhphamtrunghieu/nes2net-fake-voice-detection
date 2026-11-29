#!/bin/bash
# vast.ai onstart: ITW diagnostics (nes2net.itw_diag) + Vietnamese study v2 (nes2net.vi_bench with viXTTS, VIVOS, VSASV).
# Env: HF_TOKEN, REPO_REF. Results -> <hub_repo>/runB3_itwdiag/ and runB3_vi2/ every 3 min.
# Image pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime; pick hosts with inet cost ~0.001 $/GB (setup pulls ~15 GB).
exec >> /root/onstart.log 2>&1
set -x
export DEBIAN_FRONTEND=noninteractive OMP_NUM_THREADS=1
pip install -q huggingface_hub
cat > /root/logsync.py <<'PY'
import os, time
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
while True:
    for f in ('/root/onstart.log', '/root/itw.log', '/root/vi2.log'):
        if os.path.exists(f):
            try:
                api.upload_file(path_or_fileobj=f, path_in_repo='runB3_itwvi2_logs/' + os.path.basename(f),
                                repo_id='trinhphamtrunghieu/nes2net-runs', commit_message='vast logs')
            except Exception as e:
                print('logsync', e, flush=True)
    time.sleep(180)
PY
nohup python /root/logsync.py >> /root/logsync.out 2>&1 &
which git || (apt-get update -qq && apt-get install -y -qq git)
cd /root
[ -d repo ] || git clone -q https://github.com/trinhphamtrunghieu/nes2net-fake-voice-detection repo
cd repo && git fetch -q origin && git checkout -q "${REPO_REF:-feat/vi-zeroshot}" && pip install -q -r requirements.txt
# transformers >= 5 needs torch >= 2.6 (the image ships 2.5.1, which makes transformers disable PyTorch)
pip install -q -U 'torch>=2.6'
# the image's torchvision/torchaudio are built for torch 2.5.1 and break transformers' imports
pip uninstall -y -q torchvision torchaudio
# old brotli/zstandard from the conda image break httpx2's decoder (process() takes no keyword arguments)
pip install -q -U brotli zstandard
pip install -q gtts edge-tts uv && uv pip install -q --system coqui-tts
# coqui-tts needs torchaudio; there is no torchaudio build per torch 2.1x release, and recent torchaudio is
# almost pure Python: take the newest one without touching torch, keep it only if transformers still imports
pip install -q --no-deps -U torchaudio
python -c "import torchaudio, transformers; from transformers import Wav2Vec2Model" || pip uninstall -y -q torchaudio
python -c "import transformers, torch; from TTS.tts.models.xtts import Xtts; print('coqui OK', transformers.__version__, torch.__version__)"
python -c "from transformers import AutoConfig; AutoConfig.from_pretrained('facebook/wav2vec2-xls-r-300m'); print('hub OK')"
python -c "from transformers import Wav2Vec2Model; print('transformers OK')"
python -c "import torch,transformers,datasets;print(torch.__version__,transformers.__version__,datasets.__version__,torch.cuda.is_available())"
nvidia-smi; nproc; df -h /root
mkdir -p /root/work && cd /root/work
cat > /root/ressync.py <<'PY'
import os, time
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
W = '/root/work/work'
while True:
    for f, dst in ((f'{W}/itw_diag/results.json', 'runB3_itwdiag/results.json'), (f'{W}/vi_bench/results.json', 'runB3_vi2/results.json'),
                   ('/root/vi2.log', 'runB3_vi2/vi2.log'), ('/root/itw.log', 'runB3_itwdiag/itw.log')):
        if os.path.exists(f):
            try:
                api.upload_file(path_or_fileobj=f, path_in_repo=dst, repo_id='trinhphamtrunghieu/nes2net-runs', commit_message='itw/vi2')
            except Exception as e:
                print('ressync', e, flush=True)
    time.sleep(180)
PY
nohup python /root/ressync.py >> /root/ressync.out 2>&1 &
W=/root/work/work
# 1. runB3/avg.pth with BN recalibration (deterministic, same as the eval box)
PYTHONPATH=/root/repo python -u -m nes2net.run --no-drive --preset paper_train --set run.sanity=false --set run.B=false --set run.B_eval=true --set 'B.out="runB3"' --set 'B.eval_sets=[]' >> /root/itw.log 2>&1
echo "===== avg exit $?" >> /root/itw.log
# 2. ITW diagnostics and the Vietnamese study v2 in parallel (one 24 GB GPU is enough for both)
( PYTHONPATH=/root/repo python -u -m nes2net.itw_diag --work $W >> /root/itw.log 2>&1; echo "== ITW DIAG DONE $?" >> /root/itw.log ) &
( echo "===== $(date -u +%H:%M) synth,score,finetune,score_ft" >> /root/vi2.log
  PYTHONPATH=/root/repo python -u -m nes2net.vi_bench --work $W --stages synth,score,finetune,score_ft >> /root/vi2.log 2>&1; echo "===== exit $?" >> /root/vi2.log
  echo "===== $(date -u +%H:%M) vsasv" >> /root/vi2.log
  PYTHONPATH=/root/repo python -u -m nes2net.vi_bench --work $W --stages vsasv --detectors nes2net_official,runB3,aasist,runB3_vi_ft >> /root/vi2.log 2>&1; echo "===== exit $?" >> /root/vi2.log
  echo "== VI2 ALL DONE" >> /root/vi2.log ) &
wait
sleep 600
