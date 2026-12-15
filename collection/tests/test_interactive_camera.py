from copy import deepcopy
import pytest
from pamm.interactive_camera import SideCamera, validate_view


def test_camera_direction_stable_manual_freeze_and_rewind():
    context=dict(gripper=[0,0,1.1],yaw=0.,phase='grasp',target='a',objects={
        'a':dict(pos=[.2,0,1],support_z=.9),'b':dict(pos=[.3,0,1],support_z=.9)})
    original=deepcopy(context);camera=SideCamera()
    first=camera.resolve(context,{},branch='b0',step=4)
    assert first['lookat'][2]==1.
    context['yaw']=1.
    assert camera.resolve(context,{},branch='b0',step=5)['azimuth']==first['azimuth']
    context['gripper']=[1,0,1.1]
    assert camera.resolve(context,dict(frozen=True),branch='b0',step=6)==first
    opposite=camera.resolve(context,dict(side='right'),branch='b0',step=7)
    assert opposite['azimuth']!=first['azimuth']
    assert camera.resolve(original,{},branch='b1',step=2)==first
    assert camera.resolve(context,dict(enabled=False)) is None
    assert original['gripper']==[0,0,1.1]


def test_camera_settings_reject_unbounded_and_unknown_target():
    settings=dict(enabled=True,frozen=False,side='left',zoom=1,target=None)
    assert validate_view({'target':'a'},settings,{'a'})['target']=='a'
    for value in ({'zoom':float('nan')},{'zoom':100},{'target':'unknown'},{'enabled':'true'}):
        with pytest.raises(ValueError):validate_view(value,settings,{'a'})
