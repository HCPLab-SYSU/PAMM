"""Project 14D action statistics to the 10D fixed-lift channels."""
import argparse,json,hashlib,time,os
from pathlib import Path
ROOT=Path(os.environ.get('REAL_ROBOT_PI05_ROOT', Path(__file__).resolve().parents[1]))
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--confirm-contract',action='store_true');args=parser.parse_args()
 reports={};indices=[0,1,2,3,4,5,6,7,9,10]
 for pref in ['G','C','F','S']:
  source=ROOT/'assets'/('pi05_real_'+pref)/'real_robot'/pref/'norm_stats.json'
  d=json.loads(source.read_text())
  assert len(d['norm_stats']['actions']['q01'])==14
  d['norm_stats']['actions']={k:[v[i] for i in indices] for k,v in d['norm_stats']['actions'].items()}
  target=ROOT/'assets'/('pi05_real_fixedlift_'+pref)/'pamm'/('g1d_'+pref)/'norm_stats.json';target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(d,indent=2))
  reports[pref]=dict(source_statistics_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),target=str(target),target_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),source_action_indices=indices,state_dim=11,action_dim=10,source_indexes_unchanged=True)
 (ROOT/'manifests/fixedlift-statistics.json').write_text(json.dumps(reports,indent=2))
 if args.confirm_contract:
  contract=dict(approved=True,approved_at=time.time(),state_dim=11,action_dim=10,prompt='tidy the tables and cabinets',fixed_lift=True,camera_mapping={'color_0':'base_0_rgb','color_2':'left_wrist_0_rgb'},ignored_camera='color_1',action_fields=['left_arm.qpos[0:7]','left_ee.qpos[0]','chassis.qvel[0:2]'],state_height_retained=True,body_joystick_excluded=True,waist_not_controlled=True)
  (ROOT/'manifests/confirmed-contract.json').write_text(json.dumps(contract,indent=2))
 print(json.dumps(reports),flush=True)
if __name__=='__main__':main()
