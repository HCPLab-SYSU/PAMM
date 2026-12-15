"""Pack native Unitree observations and actions."""
import numpy as np
PROMPT='tidy the tables and cabinets'
def observation(states,color_0,color_2):
 state=np.concatenate([np.asarray(states['left_arm']['qpos']).reshape(-1),
   np.asarray(states['left_ee']['qpos']).reshape(-1),[float(states['torso']['height'])],
   np.asarray(states['chassis']['qvel']).reshape(-1)]).astype(np.float32)
 if state.shape!=(11,) or not np.isfinite(state).all():raise ValueError('Expected finite state11')
 result=dict(state=state,prompt=PROMPT)
 for key,pixels in [('color_0',color_0),('color_2',color_2)]:
  pixels=np.asarray(pixels)
  if pixels.ndim!=3 or pixels.shape[-1]!=3 or pixels.dtype!=np.uint8:raise ValueError('Expected RGB HWC uint8')
  result[key]=pixels
 return result

def command_fields(action):
 action=np.asarray(action,dtype=np.float32)
 if action.shape!=(10,) or not np.isfinite(action).all():raise ValueError('Expected finite action10')
 return {'left_arm':{'qpos':action[:7].tolist()},'left_ee':{'qpos':action[7:8].tolist()},
         'chassis':{'qvel':action[8:10].tolist()}}
