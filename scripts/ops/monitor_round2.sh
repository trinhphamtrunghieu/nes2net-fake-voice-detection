#!/bin/bash
cd /tmp && python3 -c "
from huggingface_hub import hf_hub_download, HfApi
import json
t=open(__import__('os').path.expanduser('~/.hf_token')).read().strip()
api=HfApi(token=t); fs=api.list_repo_files('trinhphamtrunghieu/nes2net-runs')
for f in sorted(x for x in fs if x.startswith('runB3_vitrack2_logs/')):
  try:
    L=[l.rstrip() for l in open(hf_hub_download('trinhphamtrunghieu/nes2net-runs',f,token=t,force_download=True)) if 'HTTP' not in l and '%|' not in l and l.strip()]
    K=[l for l in L if l.startswith('=====') or 'Traceback' in l or 'Error' in l or 'DONE' in l or 'alpha' in l]
    print('#',f.split('/')[1],len(L)); print('\n'.join(x[-200:] for x in K[-5:])); print('  LAST',L[-1][-200:] if L else '')
  except Exception as e: print(f,'n/a')
print('TTS tar:', 'vi_tts2/tts2.tar' in fs)
for f in sorted(x for x in fs if x.startswith('runB3_vitrack2/')):
  d=json.load(open(hf_hub_download('trinhphamtrunghieu/nes2net-runs',f,token=t,force_download=True)))
  c=d.get('chosen')
  if c:
    T=c['test']; print(f.split('/')[1], 'alpha',c['alpha'],'vsasv',T['vsasv_test']['pooled']['eer'],'rep',T['vsasv_test']['replay']['eer'],'tts_vi',T['tts_vi']['pooled']['eer'],'unseen',T['tts_vi']['unseen']['eer'],'tts_en',T['tts_en']['pooled']['eer'],'itw',T['itw_subset']['pooled']['eer'])
  else: print(f.split('/')[1],'alphas done', list(d.get('test',{})))
" 2>&1 | grep -v Warn
K=$(cat ~/.vast_api_key); curl -s -H "Authorization: Bearer $K" https://console.vast.ai/api/v0/users/current/ | python3 -c "import sys,json;print('credit %.3f'%json.load(sys.stdin).get('credit'))"
for k in p2 v0c; do timeout 60 kaggle kernels status hieutrinh123/nes2net-vitrack2-$k 2>&1 | tail -1; done
