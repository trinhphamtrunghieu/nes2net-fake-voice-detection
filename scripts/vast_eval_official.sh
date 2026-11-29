#!/bin/bash
# vast.ai onstart: the RELEASED Nes2Net-X checkpoint on ITW (full utterance) and ASVspoof 2021 DF (all shards) with our
# evaluation code, to check that the gap to the paper is in training, not in evaluation. Env: HF_TOKEN, REPO_REF.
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
    for f in ('/root/onstart.log', '/root/official.log'):
        if os.path.exists(f):
            try:
                api.upload_file(path_or_fileobj=f, path_in_repo='official_eval_logs/' + os.path.basename(f),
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
cat > /root/ressync.py <<'PY'
import os, time
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
while True:
    f = '/root/work/work/partA_full_results.json'
    if os.path.exists(f):
        try:
            api.upload_file(path_or_fileobj=f, path_in_repo='official_eval/partA_full_results_official.json',
                            repo_id='trinhphamtrunghieu/nes2net-runs', commit_message='official eval')
        except Exception as e:
            print('ressync', e, flush=True)
    time.sleep(300)
PY
nohup python /root/ressync.py >> /root/ressync.out 2>&1 &
echo "===== $(date -u +%H:%M) official checkpoint: ITW full utt, DF21 all shards" >> /root/official.log
PYTHONPATH=/root/repo python -u -m nes2net.run --no-drive --preset full_eval --set run.sanity=false --set run.C=false --set run.L=false \
  --set A_full.asv19_test=false --set 'A_full.hfbench=[["In-the-Wild (full utt)", "InTheWild", true], ["ASVspoof2021 DF", "ASVspoof2021_DF", false]]' >> /root/official.log 2>&1
echo "===== exit $?" >> /root/official.log
echo "== OFFICIAL DONE" >> /root/official.log
sleep 600
