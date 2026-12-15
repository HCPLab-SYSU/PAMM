"""Native field adapter shared by offline training and online policy serving."""
import bisect,dataclasses,json,os
from pathlib import Path
import numpy as np
from PIL import Image
from openpi import transforms
from openpi.training import config as cfg
ROOT=Path(os.environ.get('REAL_ROBOT_PI05_ROOT', Path(__file__).resolve().parents[1]))
SLOTS=('base_0_rgb','left_wrist_0_rgb','right_wrist_0_rgb')
CAMERA_MAPPING={0:'base_0_rgb',2:'left_wrist_0_rgb'}
STATE_DIM=11
ACTION_DIM=10
ACTION_INDICES=[0,1,2,3,4,5,6,7,9,10]
JOINT_MASK=transforms.make_bool_mask(7,-3)
@dataclasses.dataclass(frozen=True)
class Inputs(transforms.DataTransformFn):
 def __call__(self,data):
  state=np.asarray(data['state'],dtype=np.float32)
  if state.shape!=(11,) or not np.isfinite(state).all():raise ValueError('Expected finite native11 state')
  images={}
  for i,slot in CAMERA_MAPPING.items():
   pixels=np.asarray(data[f'color_{i}'])
   if pixels.ndim!=3 or pixels.shape[-1]!=3 or pixels.dtype!=np.uint8:raise ValueError('Expected HWC uint8 RGB')
   images[slot]=pixels
  images['right_wrist_0_rgb']=np.zeros_like(images['left_wrist_0_rgb'])
  result=dict(state=state,image=images,image_mask={s:np.bool_(s!='right_wrist_0_rgb') for s in SLOTS},prompt=str(data['prompt']))
  if 'actions' in data:
   actions=np.asarray(data['actions'],dtype=np.float32)
   if actions.ndim!=2 or actions.shape[-1]!=10 or not np.isfinite(actions).all():raise ValueError('Bad native actions')
   result['actions']=actions
  return result
@dataclasses.dataclass(frozen=True)
class Outputs(transforms.DataTransformFn):
 def __call__(self,data):
  actions=np.asarray(data['actions'])[...,:10]
  if not np.isfinite(actions).all():raise ValueError('Nonfinite model actions')
  return dict(actions=actions)
@dataclasses.dataclass(frozen=True)
class DeltaArm(transforms.DataTransformFn):
 def __call__(self,data):
  if 'actions' not in data:return data
  action=np.asarray(data['actions']).copy();action[...,:7]-=np.asarray(data['state'])[...,:7]
  return {**data,'actions':action}
@dataclasses.dataclass(frozen=True)
class AbsoluteArm(transforms.DataTransformFn):
 def __call__(self,data):
  action=np.asarray(data['actions']).copy();action[...,:7]+=np.asarray(data['state'])[...,:7]
  return {**data,'actions':action}
@dataclasses.dataclass(frozen=True)
class RobotDataConfig(cfg.DataConfigFactory):
 def create(self,assets_dirs,model_config):
  return dataclasses.replace(self.create_base_config(assets_dirs,model_config),
   data_transforms=transforms.Group(inputs=[Inputs(),DeltaArm()],outputs=[AbsoluteArm(),Outputs()]),
   model_transforms=cfg.ModelTransformFactory()(model_config))
class NativeDataset:
 def __init__(self,preference,horizon=30,prompt='tidy the tables and cabinets'):
  self.preference=preference;self.horizon=horizon;self.prompt=prompt
  self.manifest=json.loads((ROOT/'data'/preference/'manifest.json').read_text())
  if self.manifest['errors']:raise ValueError('Source validation failed')
  self.episodes=self.manifest['episodes'];self.offsets=np.r_[0,np.cumsum([e['frames']-horizon+1 for e in self.episodes])];self.current=None;self.cached=None
 def __len__(self):return int(self.offsets[-1])
 def __getitem__(self,index):
  ep=bisect.bisect_right(self.offsets,index)-1;start=int(index-self.offsets[ep]);spec=self.episodes[ep]
  if ep!=self.current:
   with np.load(spec['index'],allow_pickle=False) as z:self.cached={k:z[k] for k in z.files}
   self.current=ep
  rows=self.cached;actions=rows['actions'][start:start+self.horizon][:,ACTION_INDICES].copy()
  if len(actions)!=self.horizon:raise ValueError('Episode boundary crossed')
  result=dict(state=rows['state'][start].copy(),actions=actions,prompt=spec['raw_prompt'] if self.prompt=='__source__' else self.prompt)
  for camera in CAMERA_MAPPING:
   with Image.open(Path(spec['source'])/rows['images'][start,camera]) as im:result[f'color_{camera}']=np.asarray(im.convert('RGB')).copy()
  return result
 def __getstate__(self):return dict(self.__dict__,cached=None,current=None)
