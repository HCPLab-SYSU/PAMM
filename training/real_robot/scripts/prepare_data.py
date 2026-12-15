"""Index Unitree G1D observations, actions and camera frames."""
import hashlib,json,time,os
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(os.environ.get('REAL_ROBOT_PI05_ROOT', Path(__file__).resolve().parents[1]));SOURCE=Path(os.environ['REAL_ROBOT_DATA_ROOT'])
PREFERENCES=('G','C','F','S')
def numeric(row):
 s,a=row['states'],row['actions']
 state=np.asarray(s['left_arm']['qpos']+s['left_ee']['qpos']+[s['torso']['height']]+s['chassis']['qvel'],dtype=np.float32)
 action=np.asarray(a['left_arm']['qpos']+a['left_ee']['qpos']+[a['torso']['qvel']]+a['chassis']['qvel']+a['body']['qpos'],dtype=np.float32)
 if state.shape!=(11,) or action.shape!=(14,) or not np.isfinite(state).all() or not np.isfinite(action).all():raise ValueError('Expected finite state11/action14')
 return state,action

def main():
 reports={}
 for pref in PREFERENCES:
  dest=ROOT/'data'/pref;dest.mkdir(exist_ok=True);episodes=[];errors=[];allstates=[];allactions=[];source_hash=hashlib.sha256();frames=0
  for ep in sorted((SOURCE/pref).iterdir()):
   if not ep.is_dir():continue
   path=ep/'data.json'
   if not path.exists():errors.append(dict(episode=ep.name,error='missing data.json'));continue
   original=path.read_bytes();digest=hashlib.sha256(original).hexdigest();source_hash.update((ep.name+digest).encode())
   repaired=ROOT/'data/source_repairs'/pref/ep.name/'data.json'
   content=repaired.read_bytes() if repaired.exists() else original
   try:
    doc=json.loads(content);rows=doc['data'];fps=float(doc['info']['image']['fps']);assert fps==30 and len(rows)>=30
    indices=[r['idx'] for r in rows];assert indices==list(range(indices[0],indices[0]+len(rows))), 'Nonconsecutive source indices'
    states,actions=zip(*(numeric(r) for r in rows));states=np.stack(states);actions=np.stack(actions)
    images=np.asarray([[r['colors'][f'color_{i}'] for i in range(3)] for r in rows]);assert images.shape==(len(rows),3)
    available={p.name for p in (ep/'colors').iterdir() if p.is_file()}
    for values in images:
     for value in values:
      p=Path(value)
      if p.is_absolute() or p.parent!=Path('colors') or p.name not in available:raise ValueError('Missing/unsafe image '+str(p))
    for i in [0,len(rows)//2,len(rows)-1]:
     for camera in range(3):
      with Image.open(ep/images[i,camera]) as im:
       if im.size!=(640,480):raise ValueError(f'Unexpected image size {im.size}')
       im.verify()
    out=dest/(ep.name+'.npz');tmp=out.with_suffix('.tmp.npz');np.savez(tmp,state=states,actions=actions,images=images,idx=np.asarray(indices));tmp.replace(out)
    action_delta=actions.copy();action_delta[:,:7]-=states[:,:7]
    allstates.append(states);allactions.append(action_delta)
    extras={}
    for group in ['right_arm','right_ee','body']:
     arr=np.asarray([r['actions'][group]['qpos'] for r in rows],dtype=np.float32);extras[group]=dict(shape=list(arr.shape),max_abs=float(np.abs(arr).max()))
    episodes.append(dict(episode=ep.name,source=str(ep),index=str(out),frames=len(rows),windows=len(rows)-29,fps=fps,raw_prompt=doc['text'].get('goal'),source_json_sha256=digest,syntax_repair=str(repaired) if repaired.exists() else None,extra_action_fields=extras));frames+=len(rows)
   except Exception as exc:errors.append(dict(episode=ep.name,error=str(exc)))
   print(json.dumps(dict(preference=pref,episode=ep.name,prepared=len(episodes),errors=len(errors))),flush=True)
  if not episodes:raise ValueError('No valid episodes '+pref)
  states=np.concatenate(allstates);actions=np.concatenate(allactions)
  def stats(x):
   q01,q99=np.quantile(x,[.01,.99],axis=0)
   return dict(mean=x.mean(0,dtype=np.float64).tolist(),std=x.std(0,dtype=np.float64).tolist(),q01=q01.tolist(),q99=q99.tolist(),min=x.min(0).tolist(),max=x.max(0).tolist())
  norms=dict(norm_stats=dict(state=stats(states),actions=stats(actions)))
  asset=ROOT/'assets'/('pi05_real_'+pref)/('real_robot/'+pref);asset.mkdir(parents=True,exist_ok=True);(asset/'norm_stats.json').write_text(json.dumps(norms,indent=2))
  report=dict(preference=pref,episodes=episodes,errors=errors,frames=frames,valid_windows=sum(e['windows'] for e in episodes),source_fingerprint=source_hash.hexdigest(),norm_stats=str(asset/'norm_stats.json'),source_modified=False,state_dim=11,action_dim=14,horizon=30,fps=30,prepared_at=time.time(),extra_action_fields_max_abs={key:max(e['extra_action_fields'][key]['max_abs'] for e in episodes) for key in ['right_arm','right_ee','body']},prompts=sorted({e['raw_prompt'] for e in episodes}))
  (dest/'manifest.json').write_text(json.dumps(report,indent=2));reports[pref]={k:v for k,v in report.items() if k!='episodes'}
  print('PREFERENCE_PREPARED '+json.dumps(reports[pref]),flush=True)
 (ROOT/'manifests/data-preparation.json').write_text(json.dumps(reports,indent=2))
 from normalization_safeguards import apply
 apply()
if __name__=='__main__':main()
