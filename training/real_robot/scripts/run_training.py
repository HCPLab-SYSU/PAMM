"""Configure and launch π0.5 training."""
import argparse,dataclasses,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(os.environ.get('REAL_ROBOT_PI05_ROOT', Path(__file__).resolve().parents[1]))
RUNTIME=Path(os.environ.get('REAL_ROBOT_OPENPI_ROOT', Path(__file__).resolve().parents[2]/'vendor/openpi'))
sys.path[:0]=[str(Path(__file__).resolve().parents[2]),str(RUNTIME/'src'),str(RUNTIME/'packages/openpi-client/src'),str(RUNTIME/'scripts'),str(Path(__file__).resolve().parent)]
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from openpi.training import config as cfg,data_loader,optimizer,weight_loaders
from openpi.models import pi0_config
from robot_data import RobotDataConfig,NativeDataset
PREFS=('G','C','F','S')
def make_config(preference,*,steps=30000,batch=64,fsdp=2,exp='fixedlift_dual_native_base_v2',prompt='tidy the tables and cabinets'):
 return cfg.TrainConfig(name='pi05_real_fixedlift_'+preference,exp_name=exp,
  model=pi0_config.Pi0Config(pi05=True,action_horizon=30,discrete_state_input=True),
  data=RobotDataConfig(repo_id='pamm/g1d_'+preference,base_config=cfg.DataConfig(prompt_from_task=False)),
  assets_base_dir=str(ROOT/'assets'),checkpoint_base_dir=os.environ.get('REAL_ROBOT_CHECKPOINT_ROOT',str(ROOT/'checkpoints')),
  batch_size=batch,fsdp_devices=fsdp,num_workers=2,num_train_steps=steps,
  lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=1000,peak_lr=2.5e-5,decay_steps=30000,decay_lr=2.5e-6),
  optimizer=optimizer.AdamW(b1=.9,b2=.95,eps=1e-8,weight_decay=1e-10,clip_gradient_norm=1.),ema_decay=.999,
  weight_loader=weight_loaders.CheckpointWeightLoader(os.environ.get('PI05_INITIAL_PARAMS',str(ROOT/'weights/pi05_base/params'))),
  save_interval=5000,keep_period=10000,log_interval=10,wandb_enabled=False,
  policy_metadata=dict(state_dim=11,action_dim_native=10,action_horizon=30,fps=30,prompt=prompt,camera_mapping=dict(color_0='base_0_rgb',color_2='left_wrist_0_rgb'),ignored_camera='color_1',masked_slots=['right_wrist_0_rgb'],delta_joint_dimensions=list(range(7)),source_contract_pending=False,fixed_lift=True,action_fields=['left_arm.qpos[0:7]','left_ee.qpos[0]','chassis.qvel[0:2]']))
def install_dataset(prompt):
 original=data_loader.create_torch_dataset
 def factory(config,horizon,model_config):
  if config.repo_id and config.repo_id.startswith('pamm/g1d_') and config.repo_id.rsplit('_', 1)[-1] in PREFS:
   pref = config.repo_id.rsplit('_', 1)[-1]
   source = ROOT / 'data' / pref
   if (source / 'public.json').is_file():
    from public_data import PublicWindows
    return PublicWindows(source, horizon)
   return NativeDataset(pref,horizon,prompt)
  return original(config,horizon,model_config)
 data_loader.create_torch_dataset=factory

def main():
 p=argparse.ArgumentParser();p.add_argument('--preference',choices=PREFS,required=True);p.add_argument('--batch',type=int,default=64);p.add_argument('--fsdp',type=int,default=2);p.add_argument('--steps',type=int,default=30000);p.add_argument('--exp',default='fixedlift_dual_native_base_v2');p.add_argument('--prompt',default='tidy the tables and cabinets');p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--benchmark',action='store_true');p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
 if a.batch%a.fsdp:raise ValueError('Global batch must divide evenly across FSDP devices')
 if a.benchmark and (a.smoke or a.resume or not 2<=a.steps<=5 or a.exp=='fixedlift_dual_native_base_v2'):raise ValueError('Benchmark requires a separate experiment, 2-5 steps, no smoke/resume')
 c=make_config(a.preference,steps=a.steps,batch=a.batch,fsdp=a.fsdp,exp=a.exp,prompt=a.prompt)
 if a.resume:c=dataclasses.replace(c,resume=True)
 if a.benchmark:c=dataclasses.replace(c,log_interval=1,num_workers=0)
 if a.smoke:
  if a.steps!=2:raise ValueError('Smoke must have exactly two steps')
  c=dataclasses.replace(c,num_workers=0,log_interval=1,save_interval=1,keep_period=None,ema_decay=None)
 out=ROOT/'manifests'/('protocol-'+a.preference+'-'+a.exp+'.json')
 norm_path=ROOT/'assets'/c.name/'pamm'/('g1d_'+a.preference)/'norm_stats.json'
 source = ROOT/'data'/a.preference
 manifest_path = source / ('public.json' if (source/'public.json').exists() else 'manifest.json')
 out.write_text(json.dumps(dict(config=dataclasses.asdict(c),prompt=a.prompt,smoke=a.smoke,prepared_at=time.time(),norm_stats_sha256=hashlib.sha256(norm_path.read_bytes()).hexdigest(),data_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest()),indent=2,default=str))
 if a.prepare_only:print('CONFIG_PREPARED',out);return
 if not Path(c.weight_loader.params_path).is_dir():raise FileNotFoundError(c.weight_loader.params_path)
 if manifest_path.name != 'public.json' and not (a.smoke or a.benchmark):
  contract=ROOT/'manifests/confirmed-contract.json'
  if not contract.exists():raise ValueError('Missing confirmed-contract.json for the fixed-lift dataset')
  d=json.loads(contract.read_text())
  if not d.get('approved') or (d.get('state_dim')!=11 or d.get('action_dim')!=10) or d.get('prompt')!=a.prompt:raise ValueError('Unconfirmed or mismatching real-robot contract')
 install_dataset(a.prompt)
 import train
 if a.benchmark:
  train._checkpoints.save_state=lambda *args,**kwargs:None
 original_step=train.train_step
 def finite_step(config,rng,state,batch):
  import jax.numpy as jnp
  new,info=original_step(config,rng,state,batch)
  import flax.traverse_util as traversal
  before=traversal.flatten_dict(state.params.to_pure_dict())
  after=traversal.flatten_dict(new.params.to_pure_dict())
  keys=[k for k in before if 'action_out_proj' in '/'.join(map(str,k)) and getattr(before[k],'ndim',0)>1]
  if not keys:raise ValueError('Missing action output projection parameter probe')
  key=keys[0];info['action_parameter_max_delta']=jnp.max(jnp.abs(after[key]-before[key]))
  info['loss_finite']=jnp.isfinite(info['loss']);info['gradient_finite']=jnp.isfinite(info['grad_norm']);return new,info
 train.train_step=finite_step
 train.main(c)
 if a.benchmark:
  (ROOT/'manifests'/f'benchmark-{a.exp}.json').write_text(json.dumps(dict(completed=True,global_batch=a.batch,fsdp_devices=a.fsdp,steps=a.steps,ema_decay=c.ema_decay,camera_mapping=c.policy_metadata['camera_mapping'],checkpoint_saved=False),indent=2))
 if a.smoke:
  (ROOT/'manifests'/f'smoke-{a.preference}-training-complete.json').write_text(json.dumps(dict(completed=True,checkpoint=str(c.checkpoint_dir),steps=2,ema_disabled_for_smoke_only=True),indent=2))
if __name__=='__main__':main()
