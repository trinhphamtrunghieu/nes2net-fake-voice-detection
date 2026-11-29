#!/bin/bash
# vast.ai onstart: evaluate runB3 after training + ablations + zero-shot. Env: HF_TOKEN, REPO_REF.
# Results (json/csv/score files) are mirrored every 5 min to <hub_repo>/runB3_eval/, logs to runB3_eval_logs/.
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
    for f in ('/root/onstart.log', '/root/eval_stdout.log'):
        if os.path.exists(f):
            try:
                api.upload_file(path_or_fileobj=f, path_in_repo='runB3_eval_logs/' + os.path.basename(f),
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
    if os.path.isdir('/root/work/work'):
        try:
            api.upload_folder(folder_path='/root/work/work', path_in_repo='runB3_eval', repo_id='trinhphamtrunghieu/nes2net-runs',
                              allow_patterns=['*.json', '*.txt', '*.csv', '*.png', '*.jsonl'],
                              ignore_patterns=['runB3/*', '_init_*/*', '**/_shards/*', 'tb/*'], commit_message='eval results')
        except Exception as e:
            print('ressync', e, flush=True)
    time.sleep(300)
PY
nohup python /root/ressync.py >> /root/ressync.out 2>&1 &
R() { echo "===== $(date -u +%H:%M) $*" >> /root/eval_stdout.log; PYTHONPATH=/root/repo python -u -m nes2net.run --no-drive "$@" >> /root/eval_stdout.log 2>&1; echo "===== exit $?" >> /root/eval_stdout.log; }
W=/root/work/work
CK='--set ckpt.path="runB3/avg.pth"'
# 1. average the best epochs (BN recalibrated) -> runB3/avg.pth; LA19 eval, ITW 4 s, DF eval-phase 10 shards (same sets as the first evaluation)
R --preset paper_train --set run.sanity=false --set run.B=false --set run.B_eval=true --set 'B.out="runB3"'
# 2. zero-shot Vietnamese / English-control probe: our model, then the official checkpoint
R --preset vi_zeroshot --set run.sanity=false $CK && mv $W/partVI_results.json $W/partVI_results_runB3.json && mkdir -p $W/VI_runB3 && mv $W/VI_*.txt $W/VI_runB3/
R --preset vi_zeroshot --set run.sanity=false && mv $W/partVI_results.json $W/partVI_results_official.json
# 3. full test sets for our model: ITW full utterance, ASVspoof2021 LA, ASVspoof2021 DF (all shards)
R --preset full_eval --set run.sanity=false --set run.C=false --set run.L=false $CK --set A_full.asv19_test=false \
  --set 'A_full.hfbench=[["In-the-Wild (full utt)", "InTheWild", true], ["ASVspoof2021 DF", "ASVspoof2021_DF", false], ["ASVspoof2021 LA", "ASVspoof2021_LA", false]]'
mv $W/partA_full_results.json $W/partA_full_results_runB3.json; mv $W/A_full $W/A_full_runB3
# 4. back-end ablation grid (frozen XLS-R features, 3 seeds) and 5. SSL layer study
R --preset full_eval --set run.sanity=false --set run.A_full=false --set run.L=false
R --preset full_eval --set run.sanity=false --set run.A_full=false --set run.C=false
echo "== EVAL ALL DONE" >> /root/eval_stdout.log
sleep 900   # let ressync upload the last results
