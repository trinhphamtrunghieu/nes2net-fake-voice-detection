#!/bin/bash
# vast.ai onstart: Vietnamese track round 2 (nes2net/vi_track2.py). Put JOBS (';'-separated run args) and
# optionally BUILD_TTS=1 as export lines at the top of a copy of this script (vast drops env values starting with '--').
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
                api.upload_file(path_or_fileobj=f, path_in_repo='runB3_vitrack2_logs/' + os.environ.get('LOG_PREFIX', '') + os.path.basename(f),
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
pip install -q gtts edge-tts
mkdir -p /root/work && cd /root/work
W=/root/work/work; L=/root/vitrack.log; mkdir -p $W
R() { echo "===== $(date -u +%H:%M) $*" >> $L; PYTHONPATH=/root/repo python -u -m nes2net.vi_track2 --work $W "$@" >> $L 2>&1; echo "===== exit $?" >> $L; }
HASF() { python -c "from huggingface_hub import HfApi; import sys; sys.exit(0 if '$1' in HfApi().list_repo_files('trinhphamtrunghieu/nes2net-runs') else 1)"; }
until HASF vsasv_subset/vsasv_subset.tar; do echo "waiting for the VSASV subset" >> $L; sleep 120; done
if [ -n "$BUILD_TTS" ]; then HASF vi_tts2/tts2.tar || R build_tts; fi
until HASF vi_tts2/tts2.tar; do echo "waiting for the TTS sets" >> $L; sleep 120; done
IFS=';' read -ra JL <<< "$JOBS"; for j in "${JL[@]}"; do R run $j; done
echo "== VITRACK2 DONE" >> $L
sleep 600
