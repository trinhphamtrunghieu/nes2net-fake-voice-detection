#!/bin/bash
# vast.ai onstart: Vietnamese track, reduced (report/VI_PLAN.md): VSASV subset build, P0, V0/V1/V2 seed 0.
# Env: HF_TOKEN, REPO_REF, SEEDS (default 0), WAIT_FOR_SUBSET, SKIP_P0, VARIANTS (default 'V0 V1 V2'; 'auto' = pick V0 or V2 by TTS probe), FT_EPOCHS (default 3; tag gets _e<N>), LOG_PREFIX (HF log file name prefix), JOBS (';'-separated vi_track run argument lists; overrides SEEDS/VARIANTS). Results: <hub_repo>/runB3_vitrack/*.json, logs runB3_vitrack_logs/.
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
    for f in ('/root/onstart.log', '/root/vitrack.log'):
        if os.path.exists(f):
            try:
                api.upload_file(path_or_fileobj=f, path_in_repo='runB3_vitrack_logs/' + os.environ.get('LOG_PREFIX', '') + os.path.basename(f),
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
W=/root/work/work; L=/root/vitrack.log; mkdir -p $W
R() { echo "===== $(date -u +%H:%M) $*" >> $L; PYTHONPATH=/root/repo python -u -m nes2net.vi_track --work $W "$@" >> $L 2>&1; echo "===== exit $?" >> $L; }
HAS='from huggingface_hub import HfApi; import sys; sys.exit(0 if "vsasv_subset/vsasv_subset.tar" in HfApi().list_repo_files("trinhphamtrunghieu/nes2net-runs") else 1)'
if [ -n "$WAIT_FOR_SUBSET" ]; then
  until python -c "$HAS"; do echo "waiting for the VSASV subset" >> $L; sleep 120; done   # another box builds it
else
  python -c "$HAS" || R build
fi
[ -n "$SKIP_P0" ] || R run --variant P0
# VARIANTS=auto: wait for V0/V2 seeds 0+1 results, pick V2 if its mean TTS-FLEURS EER is lower than V0's, else V0
if [ "$VARIANTS" = auto ]; then
  PICK='import json,sys
from huggingface_hub import HfApi, hf_hub_download
R="trinhphamtrunghieu/nes2net-runs"; need=["V0_s0","V0_s1","V2_s0","V2_s1"]
fs=HfApi().list_repo_files(R)
if any(f"runB3_vitrack/{t}.json" not in fs for t in need): sys.exit(1)
m=lambda v: sum(json.load(open(hf_hub_download(R,f"runB3_vitrack/{v}_s{s}.json")))["eval"]["tts_fleurs_bona"]["pooled_all"]["eer"] for s in (0,1))/2
print("V2" if m("V2") < m("V0") else "V0")'
  until VARIANTS=$(python -c "$PICK"); do echo "waiting for V0/V2 results" >> $L; sleep 120; done
  echo "auto-picked variant $VARIANTS" >> $L
fi
if [ -n "$JOBS" ]; then   # explicit runs: JOBS='--variant V0 --seed 2 --wise 0.25,0.5;--variant V0b --seed 0 --lr 1e-4'
  # vast splits env values on spaces, so JOBS may use '~' instead of spaces
  IFS=';' read -ra JL <<< "${JOBS//\~/ }"; for j in "${JL[@]}"; do R run $j; done
else
for s in ${SEEDS:-0}; do for v in ${VARIANTS:-V0 V1 V2}; do R run --variant $v --seed $s --epochs ${FT_EPOCHS:-3}; done; done
fi
echo "== VITRACK DONE" >> $L
sleep 600
