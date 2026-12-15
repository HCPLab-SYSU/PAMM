"""Convert G1-D and Dex1-1 MJCF assets for robosuite.

    python -I pamm/robots/g1d_build.py SOURCE_DIR OUTPUT_DIR [--torso-parts DIR]

Use the extracted g1_d_dex1_mujoco directory as SOURCE_DIR and a new path for OUTPUT_DIR.

The output contains a planar base, arm and lift motors, waist servos and tendon-driven grippers.
The base yaw axis passes through the wheel-axle midpoint. Supplying torso collision parts
enables arm-to-torso contacts. Camera poses are installed at runtime.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np

GROUNDED_BASE_Z = 0.1113672          # supplied initial height minus the 2 mm drop found in the audit
JOINT_RENAME = {'LZ_mt_Joint': 'lift_lower_joint', 'LZ_it_Joint': 'lift_upper_joint',
                'Yaw_Joint': 'waist_pitch_joint', 'torso_Joint': 'waist_yaw_joint'}
WAIST_SERVOS = {'waist_pitch_joint': ('Yaw_Joint', 'waist_pitch_servo'),
                'waist_yaw_joint': ('torso_Joint', 'waist_yaw_servo')}
LIFT = ('lift_lower_joint', 'lift_upper_joint')
ARM_LINKS_NOT_COLLIDING_WITH_TORSO = ['shoulder_roll_link', 'shoulder_yaw_link', 'elbow_link', 'wrist_roll_link',
                                      'wrist_pitch_link', 'wrist_yaw_link']
ARM_JOINTS = ['shoulder_pitch_joint', 'shoulder_roll_joint', 'shoulder_yaw_joint', 'elbow_joint',
              'wrist_roll_joint', 'wrist_pitch_joint', 'wrist_yaw_joint']
HAND_QUAT = (math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0)   # wrist +x (approach) -> hand +z
# Finger gap in the model = GAP_AT_ZERO - 2 * drive position; the real gripper opens to 85 mm.
GAP_AT_ZERO_M = 0.0501
MAX_OPENING_M = 0.085
Q_OPEN_M = (GAP_AT_ZERO_M - MAX_OPENING_M) / 2
BASE_LIMITS = (('forward', 1.0), ('side', 1.0), ('yaw', 0.8))       # m/s, m/s, rad/s; side is always commanded 0
BASE_JOINTS = {'forward': dict(kv=5000, force=1000, frictionloss=20, armature=0.0),
               'side': dict(kv=5000, force=1000, frictionloss=20, armature=0.0),
               'yaw': dict(kv=1000, force=600, frictionloss=20, armature=2.0)}


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def qconj(q):
    return (q[0], -q[1], -q[2], -q[3])


def qrot(q, v):
    return np.array(qmul(qmul(q, (0.0, *v)), qconj(q))[1:])


def fmt(values):
    return ' '.join(f'{v:.10g}' for v in values)


def floats(text, default):
    return tuple(float(x) for x in (text or default).split())


def inline_classes(root, defaults):
    for geom in root.iter('geom'):
        cls = geom.attrib.pop('class', None)
        if cls is None:
            continue
        for key, value in defaults[cls].items():
            geom.attrib.setdefault(key, value)
        if cls == 'collision':
            geom.set('group', '0')
            geom.set('rgba', '0 0 0 0')


def find_body(root, name):
    found = root.find(f".//body[@name='{name}']")
    assert found is not None, name
    return found


def parent_map(root):
    return {child: parent for parent in root.iter() for child in parent}


def mesh_names(element):
    return {g.get('mesh') for g in element.iter('geom') if g.get('mesh')}


def asset_block(source_assets, names):
    asset = ET.Element('asset')
    for mesh in source_assets.iter('mesh'):
        if mesh.get('name') in names:
            asset.append(copy.deepcopy(mesh))
    return asset


def strip_prefix(element, prefix):
    for e in element.iter():
        for key in ('name', 'joint', 'joint1', 'joint2', 'tendon'):
            if e.get(key, '').startswith(prefix):
                e.set(key, e.get(key)[len(prefix):])


def build(source, output, torso_parts=None):
    tree = ET.parse(source / 'g1_d_robot.xml')
    src = tree.getroot()
    config = json.loads((source / 'model_config.json').read_text())
    defaults = {d.get('class'): dict(d.find('geom').attrib) for d in src.find('default').iter('default')
                if d.get('class') and d.find('geom') is not None}
    effort = {a['joint']: float(a['effort']) for a in config['actuators']}
    servo = {a.get('joint') or a.get('tendon'): a for a in src.find('actuator')}
    world = copy.deepcopy(src.find('worldbody'))
    inline_classes(world, defaults)
    agv = find_body(world, 'AGV_link')
    agv.set('pos', fmt((0, 0, GROUNDED_BASE_Z)))
    for child in list(agv):
        if child.tag in ('freejoint', 'site') or (child.tag == 'geom' and child.get('name', '').startswith('ASSUMED_')):
            agv.remove(child)
    for wheel in ('Left_Wheel_Link', 'RIght_Wheel_Link'):
        body = find_body(world, wheel)
        for child in list(body):
            if child.tag == 'joint' or (child.tag == 'geom' and child.get('contype') != '0'):
                body.remove(child)
    for joint in world.iter('joint'):
        joint.set('name', JOINT_RENAME.get(joint.get('name'), joint.get('name')))
    parents = parent_map(world)
    grippers, hands = {}, {}
    for side in ('right', 'left'):
        dex = find_body(world, f'{side}_dex1_base_link')
        wrist = parents[dex]
        wrist.remove(dex)
        dex_pos = np.array(floats(dex.get('pos'), '0 0 0'))
        dex_quat = floats(dex.get('quat'), '1 0 0 0')
        ET.SubElement(wrist, 'body', name=f'{side}_hand', pos=fmt(dex_pos), quat=fmt(HAND_QUAT))
        rel_quat = qmul(qconj(HAND_QUAT), dex_quat)
        site = dex.find(f"site[@name='{side}_grasp_center']")
        grasp = qrot(rel_quat, floats(site.get('pos'), '0 0 0'))
        dex.remove(site)
        dex.set('pos', '0 0 0')
        dex.set('quat', fmt(rel_quat))
        strip_prefix(dex, f'{side}_dex1_')
        hands[side] = dict(hand_pos=dex_pos.tolist(), dex_in_hand_quat=list(rel_quat), grasp_in_hand=grasp.tolist())
        grippers[side] = (dex, grasp)
    # robosuite expresses each arm's OSC targets in a '<arm>_center' site frame; like PandaOmron's arm base
    # it rides on the lift (torso_link), at the shoulder, aligned with the chassis while the waist is at zero.
    torso = find_body(world, 'torso_link')
    for side in ('right', 'left'):
        shoulder = find_body(torso, f'{side}_shoulder_pitch_link')
        ET.SubElement(torso, 'site', name=f'{side}_center', pos=shoulder.get('pos'), size='0.01',
                      rgba='0 0 0 0', group='1')
    for geom in find_body(world, 'head_link').findall('geom'):
        if geom.get('contype') == '0':
            geom.set('group', '3')
    torso_meshes = []
    if torso_parts is not None:
        hull = torso.find("geom[@name='collision_torso_link']")
        index = list(torso).index(hull)
        torso.remove(hull)
        for i, part in enumerate(sorted(Path(torso_parts).glob('torso_part_*.obj'))):
            name = f'col_torso_part_{i:02d}'
            torso_meshes.append((name, f'assets/torso_parts/{part.name}', part))
            torso.insert(index + i, ET.Element('geom', dict(hull.attrib, name=f'collision_torso_part_{i:02d}', mesh=name)))
        assert torso_meshes, torso_parts
    body_root = ET.Element('body', name='base', pos='0 0 0')
    body_root.append(agv)
    robot = ET.Element('mujoco', model='g1d_dex1')
    robot_assets = asset_block(src.find('asset'), mesh_names(body_root))
    for name, rel, _ in torso_meshes:
        ET.SubElement(robot_assets, 'mesh', name=name, file=rel)
    robot.append(robot_assets)
    rw = ET.SubElement(robot, 'worldbody')
    rw.append(body_root)
    act = ET.SubElement(robot, 'actuator')
    for joint in LIFT:
        lim = effort[{v: k for k, v in JOINT_RENAME.items()}[joint]]
        ET.SubElement(act, 'motor', name=joint.replace('_joint', '_motor'), joint=joint, ctrllimited='true',
                      ctrlrange=fmt((-lim, lim)))
    for joint, (source_joint, name) in WAIST_SERVOS.items():
        s = servo[source_joint]
        ET.SubElement(act, 'position', name=name, joint=joint, kp=s.get('kp'), kv=s.get('kv'),
                      forcelimited='true', forcerange=s.get('forcerange'))
    for side in ('right', 'left'):
        for joint in ARM_JOINTS:
            name = f'{side}_{joint}'
            lim = effort[name]
            ET.SubElement(act, 'motor', name=name.replace('_joint', '_motor'), joint=name, ctrllimited='true',
                          ctrlrange=fmt((-lim, lim)))
    if not torso_meshes:
        contact = ET.SubElement(robot, 'contact')
        for side in ('right', 'left'):
            for link in ARM_LINKS_NOT_COLLIDING_WITH_TORSO:
                ET.SubElement(contact, 'exclude', body1='torso_link', body2=f'{side}_{link}')
    out_files = {'robot': 'g1d_dex1_robot.xml'}
    output.mkdir(parents=True)
    ET.indent(robot)
    ET.ElementTree(robot).write(output / out_files['robot'], encoding='unicode')
    for side, (dex, grasp) in grippers.items():
        g = ET.Element('mujoco', model=f'dex1_{side}')
        g.append(asset_block(src.find('asset'), mesh_names(dex)))
        s = servo[f'{side}_dex1_drive']
        ga = ET.SubElement(g, 'actuator')
        ET.SubElement(ga, 'position', name='drive_servo', tendon='drive', kp=s.get('kp'), kv=s.get('kv'),
                      ctrllimited='true', ctrlrange=fmt((Q_OPEN_M, config['gripper']['q_closed_m'])),
                      forcelimited='true', forcerange=s.get('forcerange'))
        tendon = copy.deepcopy(src.find(f"tendon/fixed[@name='{side}_dex1_drive']"))
        strip_prefix(tendon, f'{side}_dex1_')
        ET.SubElement(g, 'tendon').append(tendon)
        eq = copy.deepcopy(src.find(f"equality/joint[@name='{side}_finger_coupling']"))
        strip_prefix(eq, f'{side}_dex1_')
        eq.set('name', 'finger_coupling')
        ET.SubElement(g, 'equality').append(eq)
        sensor = ET.SubElement(g, 'sensor')          # robosuite reads the wrist force/torque every step
        ET.SubElement(sensor, 'force', name='force_ee', site='ft_frame')
        ET.SubElement(sensor, 'torque', name='torque_ee', site='ft_frame')
        gw = ET.SubElement(g, 'worldbody')
        groot = ET.SubElement(gw, 'body', name=f'{side}_gripper', pos='0 0 0')
        ET.SubElement(groot, 'site', name='ft_frame', pos='0 0 0', size='0.01 0.01 0.01', rgba='1 0 0 0',
                      type='sphere', group='1')
        groot.append(dex)
        eef = ET.SubElement(groot, 'body', name='eef', pos=fmt(grasp), quat='1 0 0 0')
        ET.SubElement(eef, 'site', name='grip_site', pos='0 0 0', size='0.006 0.006 0.006', rgba='1 0 0 0',
                      type='sphere', group='1')
        ET.SubElement(eef, 'site', name='grip_site_cylinder', pos='0 0 0', size='0.005 10', rgba='0 1 0 0',
                      type='cylinder', group='1')
        ET.indent(g)
        out_files[f'gripper_{side}'] = f'dex1_{side}_gripper.xml'
        ET.ElementTree(g).write(output / out_files[f'gripper_{side}'], encoding='unicode')
    # Planar base: same joints/actuators as robosuite's NullMobileBase, but the yaw axis passes through
    # the wheel-axle midpoint (differential drive turns in place there; NullMobileBase pivots 0.21 m back).
    # An empty 'base' body gives the pipeline its usual 'mobilebase0_base' frame.
    axle_x = float(floats(find_body(agv, 'Left_Wheel_Link').get('pos'), '0 0 0')[0])
    b = ET.Element('mujoco', model='g1d_mobile_base')
    ba = ET.SubElement(b, 'actuator')
    for joint, lim in BASE_LIMITS:
        j = BASE_JOINTS[joint]
        ET.SubElement(ba, 'velocity', ctrllimited='true', ctrlrange=fmt((-lim, lim)), joint=f'joint_mobile_{joint}',
                      kv=fmt((j['kv'],)), name=f'actuator_mobile_{joint}', forcelimited='true',
                      forcerange=fmt((-j['force'], j['force'])))
    support = ET.SubElement(ET.SubElement(b, 'worldbody'), 'body', name='support', pos='0 0 0')
    ET.SubElement(support, 'site', name='center', type='sphere', pos='0 0 0', size='0.01', group='1', rgba='0 0 0 0')
    for joint, axis, kind in (('forward', '1 0 0', 'slide'), ('side', '0 1 0', 'slide'), ('yaw', '0 0 1', 'hinge')):
        j = BASE_JOINTS[joint]
        ET.SubElement(support, 'joint', name=f'joint_mobile_{joint}', pos=fmt((axle_x, 0, 0)) if joint == 'yaw' else '0 0 0',
                      axis=axis, type=kind, limited='false', damping='0', armature=fmt((j['armature'],)),
                      frictionloss=fmt((j['frictionloss'],)))
    ET.SubElement(support, 'body', name='base', pos='0 0 0')
    ET.indent(b)
    out_files['mobile_base'] = 'g1d_mobile_base.xml'
    ET.ElementTree(b).write(output / out_files['mobile_base'], encoding='unicode')
    used = set()
    for name in out_files.values():
        used |= {m.get('file') for m in ET.parse(output / name).getroot().iter('mesh')}
    for name, rel, part in torso_meshes:
        used.discard(rel)
        (output / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(part, output / rel)
    for rel in sorted(used):
        target = (source / rel).resolve()
        assert target.is_relative_to(source.resolve()) and target.is_file(), rel
        (output / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(target, output / rel)
    manifest = dict(source=str(source), files=out_files, hands=hands, grounded_base_z=GROUNDED_BASE_Z,
                    gripper_ctrlrange_m=[Q_OPEN_M, config['gripper']['q_closed_m']], base_limits=dict(BASE_LIMITS),
                    base_joints=BASE_JOINTS,
                    source_sha256={n: hashlib.sha256((source / n).read_bytes()).hexdigest()
                                   for n in ('g1_d_robot.xml', 'model_config.json')},
                    output_sha256={n: hashlib.sha256((output / n).read_bytes()).hexdigest() for n in out_files.values()},
                    meshes=len(used),
                    torso_collision=(dict(kind='eroded_convex_parts', parts=len(torso_meshes), source=str(torso_parts),
                                          parts_info=json.loads((Path(torso_parts) / 'parts.json').read_text())
                                          if (Path(torso_parts) / 'parts.json').is_file() else None,
                                          arm_torso_contacts=True)
                                     if torso_meshes else dict(kind='supplied_hull', arm_torso_contacts=False)))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--torso-parts', type=Path, default=None,
                   help='directory of torso_part_*.obj (g1d_torso_collision.py); arms then collide with the torso')
    a = p.parse_args()
    print(json.dumps(build(a.source, a.output, a.torso_parts), indent=1))
