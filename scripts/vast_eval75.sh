#!/bin/bash
# vast.ai onstart: evaluate runB3 after it was stopped at epoch 75 (Hieu: results by 22:30 GMT+7).
# Waits for the marker runB3/STOPPED_AT_75 on the HF run repo, then averages the best 3 epochs (BN recalibrated) and
# scores EVAL_SETS (JSON list for B.eval_sets). Env: HF_TOKEN, REPO_REF, EVAL_SETS, TAG. Results -> runB3_eval75/<TAG>.json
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
    for f in ('/root/onstart.log', '/root/eval75.log'):
        if os.path.exists(f):
            try:
                api.upload_file(path_or_fileobj=f, path_in_repo='runB3_eval75_logs/'+os.environ.get('TAG','x')+'_' + os.path.basename(f),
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
python -c "from transformers import AutoConfig; AutoConfig.from_pretrained('facebook/wav2vec2-xls-r-300m'); print('hub OK')"
python -c "from transformers import Wav2Vec2Model; print('transformers OK')"
python -c "import torch,transformers,datasets;print(torch.__version__,transformers.__version__,datasets.__version__,torch.cuda.is_available())"
nvidia-smi; nproc; df -h /root
mkdir -p /root/work && cd /root/work
until python -c 'from huggingface_hub import HfApi; import sys; sys.exit(0 if "runB3/STOPPED_AT_75" in HfApi().list_repo_files("trinhphamtrunghieu/nes2net-runs") else 1)'; do sleep 60; done
echo "===== $(date -u +%H:%M) eval epoch-75 avg: $EVAL_SETS" >> /root/eval75.log
PYTHONPATH=/root/repo python -u -m nes2net.run --no-drive --preset paper_train --set run.sanity=false --set run.B=false --set run.B_eval=true --set 'B.out="runB3"' --set "B.eval_sets=$EVAL_SETS" >> /root/eval75.log 2>&1
echo "===== exit $?" >> /root/eval75.log
python -c "
import os; from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj='/root/work/work/partB_results.json', path_in_repo='runB3_eval75/'+os.environ['TAG']+'.json', repo_id='trinhphamtrunghieu/nes2net-runs', commit_message='eval75')" >> /root/eval75.log 2>&1
echo "== EVAL75 DONE" >> /root/eval75.log
sleep 900
