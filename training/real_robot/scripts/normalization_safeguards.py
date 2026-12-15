"""Normalize channels with coincident quantiles using their observed range."""
from pathlib import Path
import json,os,numpy as np
ROOT=Path(os.environ.get('REAL_ROBOT_PI05_ROOT', Path(__file__).resolve().parents[1]))
def apply():
 reports={}
 for pref in ['G','C','F','S']:
  p=ROOT/'assets'/('pi05_real_'+pref)/'real_robot'/pref/'norm_stats.json';d=json.loads(p.read_text());adjustments=[]
  backup=p.with_name('norm_stats.raw_quantiles.json')
  if not backup.exists():backup.write_text(json.dumps(d,indent=2))
  raw=json.loads(backup.read_text())
  for key,stats in d['norm_stats'].items():
   orig=raw['norm_stats'][key];lo,hi=np.asarray(orig['q01']),np.asarray(orig['q99']);mn,mx=np.asarray(stats['min']),np.asarray(stats['max']);indices=np.flatnonzero((hi-lo<1e-6)&(mx-mn>1e-6))
   for i in indices:
    adjustments.append(dict(field=key,dimension=int(i),raw_q01=float(lo[i]),raw_q99=float(hi[i]),replacement_min=float(mn[i]),replacement_max=float(mx[i]),reason='collapsed_quantile_interval'))
    lo[i]=mn[i];hi[i]=mx[i]
   stats['q01'],stats['q99']=lo.tolist(),hi.tolist()
  p.write_text(json.dumps(d,indent=2));reports[pref]=adjustments
 (ROOT/'manifests/normalization-safeguards.json').write_text(json.dumps(reports,indent=2));return reports
if __name__=='__main__':print(json.dumps(apply(),indent=2))
