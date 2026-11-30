#!/usr/bin/env python3
"""vast.ai helper: search | create <offer> <env json> <onstart.sh> | destroy <id> | status <id> | credit.
Keys: ~/.vast_api_key (VAST_KEY_FILE) and ~/.hf_token (HF_TOKEN_FILE); the HF token is passed as instance env, never written to git."""
import json,sys,os,urllib.request
K=open(os.path.expanduser(os.environ.get('VAST_KEY_FILE', '~/.vast_api_key'))).read().strip()
def api(method,path,body=None):
    r=urllib.request.Request('https://console.vast.ai/api/v0/'+path,method=method,data=json.dumps(body).encode() if body is not None else None,
        headers={'Authorization':'Bearer '+K,'Content-Type':'application/json'})
    return json.load(urllib.request.urlopen(r,timeout=60))
if sys.argv[1]=='search':
    q={"gpu_name":{"eq":"RTX 3090"},"num_gpus":{"eq":1},"rentable":{"eq":True},"verified":{"eq":True},"reliability2":{"gt":0.97},
       "inet_down":{"gt":300},"disk_space":{"gt":100},"cpu_cores_effective":{"gt":6},"order":[["dph_total","asc"]],"type":"on-demand","limit":15}
    for o in api('POST','bundles/',q)['offers']:
        print(o['id'],o['gpu_name'],'%.3f'%o['dph_total'],'down$%.4f'%o.get('inet_down_cost',0),'%d Mbps'%o['inet_down'],o.get('geolocation'),'cpu',o['cpu_cores_effective'],'rel %.3f'%o['reliability2'])
elif sys.argv[1]=='create':
    offer=sys.argv[2]; env=json.loads(sys.argv[3]); env['HF_TOKEN']=open(os.path.expanduser(os.environ.get('HF_TOKEN_FILE', '~/.hf_token'))).read().strip()
    onstart=open(sys.argv[4]).read()
    r=api('PUT',f'asks/{offer}/',{"client_id":"me","image":"pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime","disk":120,"env":env,"onstart":onstart,"runtype":"ssh"})
    print({k:v for k,v in r.items() if k!='env'})
elif sys.argv[1]=='destroy':           # python vast_launch.py destroy <instance id>
    print(api('DELETE',f'instances/{sys.argv[2]}/'))
elif sys.argv[1]=='status':            # python vast_launch.py status <instance id>
    i=api('GET',f'instances/{sys.argv[2]}/'); i=i.get('instances',i)
    print(i.get('actual_status'), 'dph %.3f'%(i.get('dph_total') or 0), (i.get('status_msg') or '')[:100])
elif sys.argv[1]=='credit':
    print('credit %.3f'%api('GET','users/current/')['credit'])
