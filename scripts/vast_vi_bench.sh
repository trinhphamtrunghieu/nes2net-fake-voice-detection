#!/bin/bash
# vast.ai onstart: Vietnamese domain-shift study (nes2net.vi_bench). Env: HF_TOKEN, REPO_REF.
# Results mirrored every 5 min to <hub_repo>/runB3_vi/, logs to runB3_vi_logs/.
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
    for f in ('/root/onstart.log', '/root/vi_stdout.log'):
        if os.path.exists(f):
            try:
                api.upload_file(path_or_fileobj=f, path_in_repo='runB3_vi_logs/' + os.path.basename(f),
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
pip install -q gtts edge-tts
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
    d = '/root/work/work/vi_bench'
    if os.path.isdir(d):
        try:
            api.upload_folder(folder_path=d, path_in_repo='runB3_vi', repo_id='trinhphamtrunghieu/nes2net-runs',
                              allow_patterns=['*.json', '*.txt', '*.csv', 'ft/*.log', 'ft/*.jsonl'], commit_message='vi results')
        except Exception as e:
            print('ressync', e, flush=True)
    time.sleep(300)
PY
nohup python /root/ressync.py >> /root/ressync.out 2>&1 &
W=/root/work/work
L=/root/vi_stdout.log
R() { echo "===== $(date -u +%H:%M) $*" >> $L; PYTHONPATH=/root/repo "$@" >> $L 2>&1; echo "===== exit $?" >> $L; }
# 1. rebuild runB3/avg.pth (deterministic: same epochs, same BN-recal seed as the eval box)
R python -u -m nes2net.run --no-drive --preset paper_train --set run.sanity=false --set run.B=false --set run.B_eval=true --set 'B.out="runB3"' --set 'B.eval_sets=[]'
# 2. synthesise the test sentences with every system that runs in this env (mms, gtts, edge_f, edge_m)
R python -u -m nes2net.vi_bench --work $W --stages synth
# 3. viXTTS voice cloning in its own venv (coqui-tts pins transformers < 5)
python -m venv /root/xtts && /root/xtts/bin/pip install -q coqui-tts librosa pyarrow soundfile huggingface_hub >> $L 2>&1
R /root/xtts/bin/python -u /root/repo/scripts/vixtts_synth.py $W/vi_bench/tts/test/vixtts test
# 4. zero-shot scores of the three detectors (+ VSASV if the public copy has spoofs)
R python -u -m nes2net.vi_bench --work $W --stages score,vsasv
# 5. fine-tune runB3 on FLEURS-train bona vs {mms, gtts}; score again (edge_f / edge_m / vixtts stay unseen)
R python -u -m nes2net.vi_bench --work $W --stages finetune,score_ft
echo "== VI ALL DONE" >> $L
sleep 900
