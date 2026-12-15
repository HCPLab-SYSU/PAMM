"""Register and update MuJoCo weld constraints for grasp assistance."""
import os
import re
import xml.etree.ElementTree as ET
import numpy as np

PREFIX = 'mm_grasp_weld_'


def mode():
    value = os.environ.get('PAMM_GRASP_ATTACHMENT', 'position')
    if value not in ('position', 'weld'):
        raise ValueError('PAMM_GRASP_ATTACHMENT must be position or weld')
    return value


def add_slots(model, objects):
    """Reserve inactive constraints before compilation; no asset filtering."""
    if os.environ.get('PAMM_GRASP_ASSIST', '1') == '0' or mode() != 'weld':
        return
    root = model.root
    owner = next((body for body in root.iter('body') if any(
        site.get('name') == 'gripper0_right_grip_site' for site in body.findall('site'))), None)
    if owner is None:
        raise ValueError('Cannot identify the rigid gripper frame for grasp welds')
    equality = root.find('equality')
    if equality is None:
        equality = ET.SubElement(root, 'equality')
    existing = {element.get('name') for element in equality}
    for name, obj in objects.items():
        if not re.fullmatch(r'o\d+', name):
            continue
        key = PREFIX + obj.root_body
        if key not in existing:
            ET.SubElement(equality, 'weld', name=key, body1=owner.get('name'),
                body2=obj.root_body, active='false', solref='0.01 1',
                solimp='0.95 0.99 0.001', torquescale='0.1')


def _native(sim):
    return sim.model._model, sim.data._data


def slots(sim):
    import mujoco
    model, _ = _native(sim)
    return [i for i in range(model.neq) if
            (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, i) or '').startswith(PREFIX)]


def capture(sim, body):
    """Activate at the current pose, including the object's actual orientation."""
    import mujoco
    model, data = _native(sim)
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, PREFIX + body)
    if index < 0:
        raise ValueError('Model was not compiled with a grasp constraint for ' + body)
    # A fresh geometry-only view avoids both stale mj_step caches and mutations
    # to the live solver warm start. Capturing must not snap the physical pose.
    view = mujoco.MjData(model)
    view.qpos[:] = data.qpos
    view.mocap_pos[:] = data.mocap_pos
    view.mocap_quat[:] = data.mocap_quat
    mujoco.mj_kinematics(model, view)
    first, second = int(model.eq_obj1id[index]), int(model.eq_obj2id[index])
    rotation = view.xmat[first].reshape(3, 3)
    relative_position = rotation.T @ (view.xpos[second] - view.xpos[first])
    relative_rotation = rotation.T @ view.xmat[second].reshape(3, 3)
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, relative_rotation.ravel())
    data.eq_active[slots(sim)] = False
    model.eq_data[index, :3] = 0.
    model.eq_data[index, 3:6] = relative_position
    model.eq_data[index, 6:10] = quaternion
    data.eq_active[index] = True
    return dict(schema='physical_grasp_weld/1', name=PREFIX + body,
                relative_position=relative_position.tolist(), relative_quaternion=quaternion.tolist())


def release(sim):
    _, data = _native(sim)
    data.eq_active[slots(sim)] = False


def checkpoint(sim):
    import mujoco
    model, data = _native(sim)
    indices = slots(sim)
    if not indices:
        return None
    return dict(schema='physical_grasp_weld/1', constraints=[dict(
        name=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, i),
        parameters=model.eq_data[i].tolist(), active=bool(data.eq_active[i])) for i in indices])


def restore(sim, saved):
    if saved is None:
        return
    import mujoco
    if saved.get('schema') != 'physical_grasp_weld/1':
        raise ValueError('Unsupported grasp constraint checkpoint')
    model, data = _native(sim)
    expected = set(slots(sim))
    rows = []
    for row in saved['constraints']:
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, row['name'])
        if index not in expected:
            raise ValueError('Grasp constraint checkpoint/model mismatch')
        expected.remove(index)
        values = np.asarray(row['parameters'], float)
        if values.shape != (11,) or not np.isfinite(values).all():
            raise ValueError('Invalid grasp constraint parameters')
        rows.append((index, values, row['active']))
    if expected:
        raise ValueError('Incomplete grasp constraint checkpoint')
    for index, values, active in rows:
        model.eq_data[index] = values
        data.eq_active[index] = active
