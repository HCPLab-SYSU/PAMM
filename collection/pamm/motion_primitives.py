"""Closed-loop arm and base primitives for mobile manipulation in RoboCasa."""
from __future__ import annotations
import os
import numpy as np
from .job_progress import motion_phase

# Fixture-footprint layer of the navigation grid, keyed by model, grid extent and
# container poses (see ArmController._build_nav_grid).
_STATIC_FIXTURE_GRIDS = {}


def live_regions(env, fixture, exclude_main=True):
    """Return the world centres, half-extents and rotations of the fixture's live box regions."""
    m, d = env.sim.model, env.sim.data
    fxname = getattr(fixture, "name", "")
    out = []
    if not fxname:
        return out
    for g in range(m.ngeom):
        gn = m.geom_id2name(g) or ""
        if fxname not in gn or "_reg_" not in gn or int(m.geom_type[g]) != 6:
            continue
        if exclude_main and gn.endswith("_reg_main"):
            continue
        out.append((np.array(d.geom_xpos[g], float),
                    np.array(m.geom_size[g], float),
                    np.array(d.geom_xmat[g], float).reshape(3, 3)))
    return out


def obj_in_container_live(env, obj_name, fixture):
    from .home_status import evaluate_home
    return bool(evaluate_home(env, obj_name, fixture))


def _obj_in_container_geometry(env, obj_name, fixture, tol=0.02):
    """Check the object's horizontal footprint and bottom height in the fixture's moving regions."""
    regions = live_regions(env, fixture)
    if not regions:
        return False
    try:
        from .tray_geometry import collision_points
        pts = collision_points(env, obj_name)
    except (KeyError, ValueError, AttributeError, IndexError):
        return None
    # Tall objects can extend above the rim while resting inside the container.
    for c, h, R in regions:
        loc = (pts - c) @ R              # 逐点 R.T@(p-c): 世界→区域局部
        if not bool(np.all(np.abs(loc[:, :2]) <= h[:2] + tol)):
            continue
        zmin = float(loc[:, 2].min())    # 物体最低点 = 支撑面
        # Allow clearance for the thickness of the floor collision geometry.
        tol_bottom = max(float(tol), 0.08)
        if (-h[2] - tol_bottom) <= zmin <= h[2]:
            return True
    return False


def inside_margins(env, obj_name, fixture, tol=0.02):
    """Return signed footprint and bottom-height margins for the best-fitting region, in metres."""
    regions = live_regions(env, fixture)
    if not regions:
        return None
    try:
        from .tray_geometry import collision_points
        pts = collision_points(env, obj_name)
    except (KeyError, ValueError, AttributeError, IndexError):
        return None
    best = None
    for c, h, R in regions:
        loc = (pts - c) @ R
        ox = float(np.abs(loc[:, 0]).max())
        oy = float(np.abs(loc[:, 1]).max())
        zmin = float(loc[:, 2].min())
        tb = max(float(tol), 0.08)
        rec = {"dx": round(ox - (float(h[0]) + tol), 3),
               "dy": round(oy - (float(h[1]) + tol), 3),
               "dz_lo": round(zmin + float(h[2]) + tb, 3),
               "dz_hi": round(float(h[2]) - zmin, 3),
               "half": [round(float(h[0]), 3), round(float(h[1]), 3), round(float(h[2]), 3)],
               # off_max includes displacement from the region centre. half_obj measures the footprint itself.
               "off_max": [round(ox, 3), round(oy, 3)],
               "half_obj": [round(float(loc[:, 0].max() - loc[:, 0].min()) * 0.5, 3),
                            round(float(loc[:, 1].max() - loc[:, 1].min()) * 0.5, 3)]}
        score = max(rec["dx"], rec["dy"], -rec["dz_lo"], -rec["dz_hi"])
        if best is None or score < best[0]:
            best = (score, rec)
    return best[1] if best else None


def _obj_inside(env, obj_name, fixture):
    if live_regions(env, fixture):
        return obj_in_container_live(env, obj_name, fixture)
    try:
        import robocasa.utils.object_utils as OU
        return bool(OU.obj_inside_of(env, obj_name, fixture))
    except Exception:
        return False


def container_place_target(env, fixture, slot=0, n_slots=1):
    """Choose a placement slot in the fixture's interior and return its world coordinates."""
    m = env.sim.model
    fxname = getattr(fixture, "name", "")
    has_hinge = False
    slide_keys = []
    for j in range(m.njnt):
        jn = m.joint_id2name(j) or ""
        if not (fxname and fxname in jn):
            continue
        jt = int(m.jnt_type[j])
        if jt == 3:                                  # mjJNT_HINGE
            has_hinge = True
        elif jt == 2:                                # mjJNT_SLIDE → 子隔间键
            slide_keys.append(jn[len(fxname):].lstrip("_").split("_joint")[0])
    best, fallback = None, None
    best_half, fb_half = None, None
    for k, v in fixture.get_int_sites(relative=False).items():
        p0, px, py, pz = map(np.array, v)
        c = p0 + 0.5 * ((px - p0) + (py - p0) + (pz - p0))
        half = 0.5 * np.array([np.linalg.norm(px - p0), np.linalg.norm(py - p0),
                               np.linalg.norm(pz - p0)])
        if fallback is None or c[2] < fallback[2]:
            fallback, fb_half = c, half
        if has_hinge and any(k in sk or sk.startswith(k) for sk in slide_keys):
            continue                                 # 被 slide 单独封住 → 开 hinge 门进不去
        if best is None or c[2] < best[2]:
            best, best_half = c, half
    c_static = np.asarray(best if best is not None else fallback, dtype=float)
    half = best_half if best is not None else fb_half
    # A drawer's region moves with its slide.
    center, R_reg = c_static, None
    if half is not None:
        for cc, hh, RR in live_regions(env, fixture):
            if float(np.max(np.abs(hh - half))) < 0.01:
                center, half, R_reg = np.asarray(cc, float), np.asarray(hh, float), RR
                break
    if n_slots > 1 and half is not None:
        ax = 0 if float(half[0]) >= float(half[1]) else 1
        u = np.asarray(R_reg[:, ax], float) if R_reg is not None else np.eye(3)[ax]
        # Use both horizontal axes when splitting the compartment into four or more slots.
        if int(n_slots) >= 4:
            import math
            nc = int(math.ceil(math.sqrt(float(int(n_slots)))))      # 列数(沿长轴)
            nr = int(math.ceil(float(int(n_slots)) / float(nc)))     # 行数(沿短轴)
            ay = 1 - ax
            v = np.asarray(R_reg[:, ay], float) if R_reg is not None else np.eye(3)[ay]
            k = int(slot) % int(n_slots)
            fu = (float(k % nc) + 0.5) / float(nc) - 0.5
            fv = (float(k // nc) + 0.5) / float(nr) - 0.5
            center = (np.asarray(center, float)
                      + u * (2.0 * float(half[ax]) * 0.8 * fu)
                      + v * (2.0 * float(half[ay]) * 0.8 * fv))
        else:
            frac = (float(int(slot) % int(n_slots)) + 0.5) / float(n_slots) - 0.5    # ∈(-0.5, 0.5)
            center = np.asarray(center, float) + u * (2.0 * float(half[ax]) * 0.8 * frac)
    return np.asarray(center, dtype=float)


def _obj_footprint_half(env, obj_body, u, v):
    """Return collision half-extents projected onto the two horizontal axes."""
    name = obj_body[:-5] if obj_body.endswith("_main") else obj_body
    from .tray_geometry import collision_points
    pts = collision_points(env, name)[:, :2]
    pu = pts @ np.asarray(u, float)
    pv = pts @ np.asarray(v, float)
    return float((pu.max() - pu.min()) * 0.5), float((pv.max() - pv.min()) * 0.5)


def exposed_place_target(env, ctrl, fixture, obj_body, slot=0, n_slots=1):
    """Find a placement point in the exposed drawer opening and return its clearance measurements."""
    diag = {}
    pull, _aabb, _c0 = ctrl._slide_pull_dir(fixture)
    adr, rng = ctrl._slide_joint(fixture)
    regs = live_regions(env, fixture)
    frac = float(ctrl.slide_open_frac(fixture))
    if adr is not None and (pull is None or not regs):
        return None, {"frac": round(frac, 3), "why": "closed_or_no_region"}
    if pull is None or adr is None or not regs:
        return container_place_target(env, fixture, slot=slot, n_slots=n_slots), diag
    ov = rng[0] if abs(rng[0]) >= abs(rng[1]) else rng[1]
    pp = np.asarray(pull, float)
    lat = np.array([-pp[1], pp[0]], float)
    # 多隔间时取「沿拉出方向最靠外」的那块 —— 开着的就是它(与 _slide_pull_dir 同一朝向)
    best = None
    for cc, hh, RR in regs:
        c2 = np.asarray(cc, float)
        p2 = float(np.dot(c2[:2], pp))
        if best is None or p2 > best[0]:
            best = (p2, c2, np.asarray(hh, float), np.asarray(RR, float))
    cp, c3, half, R3 = best
    hp = float(np.dot(np.abs(half), np.abs(R3.T @ np.append(pp, 0.0))))
    hl = float(np.dot(np.abs(half), np.abs(R3.T @ np.append(lat, 0.0))))
    # Measure the cabinet lip from the sliding interior region and the slide travel.
    shell = (cp + hp) - frac * abs(float(ov))
    op, ol = _obj_footprint_half(env, obj_body, pp, lat)
    _mn = max(0.06, op + 0.04)
    lo_ok = max(cp - hp, shell) + _mn
    hi_ok = cp + hp - (op + 0.01)
    diag = {"frac": round(frac, 3), "shell": round(shell, 3),
            "cav": [round(cp - hp, 3), round(cp + hp, 3)],
            "ok": [round(lo_ok, 3), round(hi_ok, 3)],
            "obj_half": [round(op, 3), round(ol, 3)]}
    if ol + .01 > hl:
        return None, dict(diag, why='lateral_footprint_too_large')
    if hi_ok <= lo_ok:
        return None, diag
    n = max(1, int(n_slots))
    k = int(slot) % n
    if n >= 4:
        import math
        nc = int(math.ceil(math.sqrt(float(n))))
        nr = int(math.ceil(float(n) / float(nc)))
        ci, ri = k % nc, k // nc
    else:
        nc, nr, ci, ri = n, 1, k, 0

    def _slot_pos(i, cnt, a, b):
        if cnt <= 1 or b <= a:
            return 0.5 * (a + b)
        return a + (b - a) * (float(i) + 0.5) / float(cnt)

    tp = _slot_pos(ci, nc, lo_ok, hi_ok)
    hl_ok = max(0.0, hl - ol - 0.01)
    tl = _slot_pos(ri, nr, -hl_ok, hl_ok) if nr > 1 else 0.0
    from .tray_geometry import collision_points
    occupied = []
    for other in env.objects:
        if other == obj_body.removesuffix("_main"):
            continue
        points = collision_points(env, other)
        local = (points-c3) @ R3
        if local[:, 2].max() < -half[2]-.02 or local[:, 2].min() > half[2]+.25:
            continue
        projected = np.column_stack((points[:, :2] @ pp, points[:, :2] @ lat))
        occupied.append(np.array([projected.min(0), projected.max(0)]))
    lateral_center = float(np.dot(c3[:2], lat))
    preferred = np.array([tp, lateral_center+tl])
    low, high = np.array([lo_ok, lateral_center-hl_ok]), np.array([hi_ok, lateral_center+hl_ok])
    half_object = np.array([op, ol])
    from .capacity_packing import pack_rectangles
    from .home_status import evaluate_home
    name = obj_body.removesuffix('_main')
    semantic = getattr(ctrl, '_semantic_specs', {})
    peers = [other for other, spec in semantic.items() if other != name
             and spec.get('home') == semantic.get(name, {}).get('home')
             and not evaluate_home(env, other, fixture, spec.get('home'), ctrl)]
    items = [dict(name=name, half=half_object, low=low, high=high, preferred=preferred)]
    for other in peers:
        peer_op, peer_ol = _obj_footprint_half(env, other+'_main', pp, lat)
        items.append(dict(name=other, half=[peer_op, peer_ol],
            low=[max(cp-hp, shell)+max(.06, peer_op+.04), lateral_center-hl+peer_ol+.01],
            high=[cp+hp-peer_op-.01, lateral_center+hl-peer_ol-.01]))
    assignment, packing = pack_rectangles(items, occupied)
    diag.update(packing=packing, pending=[item['name'] for item in items],
                footprint_basis='current_collision_pose',
                assignment=None if assignment is None else {n:p.tolist() for n,p in assignment.items()})
    target_point = None if assignment is None else assignment[name]
    if target_point is None:
        return None, dict(diag, why="occupied_capacity", occupied=len(occupied))
    tp, tl = float(target_point[0]), float(target_point[1]-lateral_center)
    xy = pp * tp + lat * (float(np.dot(c3[:2], lat)) + tl)
    diag["proj"] = [round(tp, 3), round(tl, 3)]
    diag["slot_gap"] = round((hi_ok - lo_ok) / float(max(nc, 1)), 3)
    return np.array([float(xy[0]), float(xy[1]), float(c3[2])]), diag


class ArmController:
    """封装 PandaOmron 的 OSC 闭环运动原语。所有 primitive 内部 env.step, 可选 on_step 回调录数据。"""

    def __init__(self, env, gain=8.0, on_step=None):
        self.env = env
        env._mm_controller = self
        self.gain = gain
        self.on_step = on_step
        from .job_progress import active_progress
        if active_progress() is not None:
            active_progress().bind(self)
        self._hold_yaw = None
        r = env.robots[0]
        self.dim = env.action_dim
        sp = dict(r._action_split_indexes)
        self.a0, self.a1 = sp["right"]
        self.g0, self.g1 = sp["right_gripper"]
        self.t0 = sp["torso"][0] if "torso" in sp else None    # torso action idx(抬升 eef 够高处)
        # Map the base velocity channels to forward, lateral and yaw commands.
        self.bb0, self.bb1 = sp["base"] if "base" in sp else (None, None)
        try:
            self.torso_adr = env.sim.model.get_joint_qpos_addr("mobilebase0_joint_torso_height")
        except Exception:
            self.torso_adr = None
        self.bf = env.sim.model.get_joint_qpos_addr("mobilebase0_joint_mobile_forward")
        self.bs = env.sim.model.get_joint_qpos_addr("mobilebase0_joint_mobile_side")
        self.byaw = env.sim.model.get_joint_qpos_addr("mobilebase0_joint_mobile_yaw")
        # Save the arm's rest configuration in the base frame.
        self.arm_adr = [env.sim.model.get_joint_qpos_addr(j) for j in r.robot_joints]
        self.arm_q0 = np.array([env.sim.data.qpos[a] for a in self.arm_adr])
        self._base_geom_ids = self._collect_base_geom_ids()
        # Grasp height fractions are indexed by the body's simulation name.
        self.grasp_frac = {}
        self._sticky_body = None
        self._sticky_down = 0.0
        self._sticky_grasp = None
        self._transport_anchor = None
        self.grasp_assist = os.environ.get("PAMM_GRASP_ASSIST", "1") != "0"
        from .grasp_constraint import mode
        self.grasp_attachment_mode = mode()
        from .furniture_guard import install
        install(self)

    def gripper_holding_anything(self):
        """Conservative proximity interlock, excluding verified supported releases."""
        if getattr(self, '_sticky_body', None) is not None:
            return True
        d = self.env.sim.data
        ee = self.eef()
        for obj in getattr(self.env, "objects", {}).values():
            try:
                p = np.array(d.body_xpos[self.env.obj_body_id[obj.name]], float)
            except Exception:
                continue
            if float(np.linalg.norm(p - ee)) < 0.08:
                # Counter release may stop without lifting a separated hand.
                # Proximity alone must not contradict measured detachment.
                from .release_verify import confirmed_detached_support
                if confirmed_detached_support(self, obj.name + '_main'):
                    continue
                return True
        return False

    def _calibrate_rest_pose(self):
        """Compute the rest reference in private FK data, preserving live physics."""
        import mujoco
        model, data = self.env.sim.model, self.env.sim.data
        probe = mujoco.MjData(model._model)
        probe.qpos[:] = data.qpos
        probe.mocap_pos[:] = data.mocap_pos
        probe.mocap_quat[:] = data.mocap_quat
        for address, value in zip(self.arm_adr, self.arm_q0):
            probe.qpos[address] = value
        mujoco.mj_kinematics(model._model, probe)
        base = model.body_name2id('mobilebase0_base')
        site = model.site_name2id('gripper0_right_grip_site')
        rotation = probe.xmat[base].reshape(3, 3)
        origin = np.r_[probe.xpos[base, :2], 0.]
        self._rest_eef_base = rotation.T @ (probe.site_xpos[site] - origin)
        self._rest_R_base = rotation.T @ probe.site_xmat[site].reshape(3, 3)
        self._rest_torso = float(data.qpos[self.torso_adr]) if self.torso_adr is not None else -1.

    @motion_phase
    def reset_arm(self):
        """Return the empty arm to its calibrated pose using recorded controller steps."""
        if self.gripper_holding_anything():
            print("    [reset_arm] 持物联锁: 末端 0.08m 内有物体 => 跳过复位", flush=True)
            return False
        if getattr(self, "_rest_eef_base", None) is None:
            self._calibrate_rest_pose()
        _bxy = self.obj_pos("mobilebase0_base")[:2]
        _R = self._base_R()
        _tgt = np.array([_bxy[0], _bxy[1], 0.0]) + _R @ self._rest_eef_base
        # Express the rest target at the current torso height.
        _tc = getattr(self, "_rest_torso", None)
        if (_tc is not None and float(_tc) >= 0.0
                and self.torso_adr is not None):
            _dt = float(self.env.sim.data.qpos[self.torso_adr]) - float(_tc)
            if abs(_dt) > 0.02:
                print("    [reset_arm] 躯干补偿: 标定%.3f→现%.3f ⇒ 目标 z %+.3f"
                      % (float(_tc), float(_tc) + _dt, _dt), flush=True)
                _tgt = _tgt + np.array([0.0, 0.0, _dt])
        _rb = getattr(self, "_rest_R_base", None)
        _Rt = (_R @ _rb) if _rb is not None else None
        pen0 = self.base_penetration()
        for _t in range(150):
            _pen = self.base_penetration()
            if _pen < pen0 - 0.02:
                print("    [reset_arm] 伺服中穿透加深 %.3f -> %.3f => 提前停止" % (pen0, _pen), flush=True)
                return False
            _Rs = np.array(self.env.sim.data.get_site_xmat("gripper0_right_grip_site"),
                           dtype=float).reshape(3, 3)
            _perr = float(np.linalg.norm(_tgt - self.eef()))
            if _Rt is not None:
                _Re = _Rt @ _Rs.T
                _ang = float(np.arccos(np.clip((np.trace(_Re) - 1.0) * 0.5, -1.0, 1.0)))
            else:
                _Re, _ang = None, 0.0
            if _perr < 0.035 and np.degrees(_ang) < 12.0:
                print("    [reset_arm] 收敛(%d步): 位置残差%.3f 姿态残差%.0f° tilt=%.0f°"
                      % (_t + 1, _perr, np.degrees(_ang), self.grip_tilt_deg()),
                      flush=True)
                return True
            act = np.zeros(self.dim)
            act[self.a0:self.a0 + 3] = np.clip(self.gain * (_R.T @ (_tgt - self.eef())), -1, 1)
            if _ang > 1e-4:
                _axis = np.array([_Re[2, 1] - _Re[1, 2],
                                  _Re[0, 2] - _Re[2, 0],
                                  _Re[1, 0] - _Re[0, 1]], dtype=float) / (2.0 * np.sin(_ang))
                act[self.a0 + 3:self.a0 + 6] = np.clip(2.0 * (_R.T @ (_axis * _ang)), -1, 1)
            act[self.g0:self.g1] = -1.0
            self.env.step(act)
            self._post_step_sticky()
            if self.on_step is not None:
                self.on_step(act)
        _t3, _r3, _y3 = self.grip_ori_report()
        print("    [reset_arm] 150步未收敛(判失败): 位置残差%.3f 姿态残差%.0f°"
              " tilt=%.0f° 相对锚%.0f° 躯干 标定%.3f→现%.3f%s"
              % (float(np.linalg.norm(_tgt - self.eef())), np.degrees(_ang),
                 _t3, _r3, float(getattr(self, "_rest_torso", -1.0)),
                 (float(self.env.sim.data.qpos[self.torso_adr])
                  if self.torso_adr is not None else -1.0),
                 self._contact_report()), flush=True)
        if not getattr(self, "_in_waypoint_recovery", False):
            from pamm.arm_recovery import recover_arm
            self._in_waypoint_recovery = True
            try:
                if recover_arm(self):
                    return self.reset_arm()
            finally:
                self._in_waypoint_recovery = False
        return False

    def set_torso(self, target_h, grip=-1.0, max_steps=150, tol=0.008):
        """Drive the torso toward target_h in metres."""
        if self.t0 is None:
            return
        target_h = float(np.clip(target_h, 0.0, 0.34))
        for _ in range(max_steps):
            cur = float(self.env.sim.data.qpos[self.torso_adr]) if self.torso_adr is not None else 0.0
            err = target_h - cur
            if abs(err) < tol:
                break
            act = np.zeros(self.dim)
            act[self.t0] = float(np.clip(err * 20.0, -1, 1))   # +升 -降
            act[self.g0:self.g1] = grip
            self.env.step(act)
            self._post_step_sticky()
            if self.on_step is not None:
                self.on_step(act)

    def hard_set_torso(self, h):
        """Set the torso joint position and synchronize its controller target."""
        h = float(np.clip(h, 0.0, 0.34))
        if self.torso_adr is not None:
            self.env.sim.data.qpos[self.torso_adr] = h
            self.env.sim.forward()
        try:
            tc = self.env.robots[0].composite_controller.part_controllers["torso"]
            tc.goal_qpos = np.array([h])
        except Exception:
            pass

    # ---- 状态读取 ----
    def eef(self):
        # Read the live site transform after moving the base.
        return np.array(self.env.sim.data.get_site_xpos("gripper0_right_grip_site"))

    def obj_pos(self, body):
        return np.array(self.env.sim.data.get_body_xpos(body))

    def _base_R(self):
        return self.env.sim.data.get_body_xmat("mobilebase0_base")

    def _obj_qadr(self, body):
        """Return the starting qpos index of the object free joint."""
        jid = self.env.sim.model.body_jntadr[self.env.sim.model.body_name2id(body)]
        return int(self.env.sim.model.jnt_qposadr[jid])

    def reattach(self, body, down=0.0):
        """Move the object to the gripper site and clear its free-joint velocity."""
        adr = self._obj_qadr(body)
        gp = np.array(self.env.sim.data.get_site_xpos("gripper0_right_grip_site"))
        self.env.sim.data.qpos[adr:adr + 3] = gp - np.array([0, 0, down])
        jid = self.env.sim.model.body_jntadr[self.env.sim.model.body_name2id(body)]
        dofadr = int(self.env.sim.model.jnt_dofadr[jid])
        self.env.sim.data.qvel[dofadr:dofadr + 6] = 0.0
        self.env.sim.forward()

    def _capture_grasp(self, body):
        if not self.grasp_assist:
            self._sticky_body = None
            self._sticky_grasp = None
            return
        from pamm.grasp_attachment import capture
        d = self.env.sim.data
        rotation = np.array(d.get_site_xmat("gripper0_right_grip_site")).reshape(3, 3)
        relative = capture(self.eef(), rotation, self.obj_pos(body),
                           np.array(d.get_body_xmat(body)).reshape(3, 3))
        self._sticky_body = body
        self._sticky_grasp = (body, *relative)
        self._sticky_down = float(self.eef()[2] - self.obj_pos(body)[2])
        if getattr(self, 'grasp_attachment_mode', 'position') == 'weld':
            from .grasp_constraint import capture as capture_constraint
            self._grasp_constraint_capture = capture_constraint(self.env.sim, body)

    def _post_step_sticky(self):
        """Follow the grasp offset; let contact dynamics determine orientation."""
        if not self.grasp_assist:
            return
        if getattr(self, 'grasp_attachment_mode', 'position') == 'weld':
            # MuJoCo solves all six attachment constraints during physics.
            # No post-step position, orientation, or velocity corrections.
            return
        if self._sticky_body is None:
            return
        from pamm.grasp_attachment import follow
        if self._sticky_grasp is None or self._sticky_grasp[0] != self._sticky_body:
            self._capture_grasp(self._sticky_body)
        adr = self._obj_qadr(self._sticky_body)
        gp = np.array(self.env.sim.data.get_site_xpos("gripper0_right_grip_site"))
        rotation = np.array(self.env.sim.data.get_site_xmat("gripper0_right_grip_site")).reshape(3, 3)
        position, _ = follow(gp, rotation, *self._sticky_grasp[1:])
        self.env.sim.data.qpos[adr:adr + 3] = position
        # Finger contacts determine the object's orientation.
        self._sticky_down = float(gp[2] - position[2])
        jid = self.env.sim.model.body_jntadr[self.env.sim.model.body_name2id(self._sticky_body)]
        dofadr = int(self.env.sim.model.jnt_dofadr[jid])
        self.env.sim.data.qvel[dofadr:dofadr + 6] = 0.0
        self.env.sim.forward()

    def base_penetration(self):
        """Return the most negative shoulder-link contact distance against furniture, in metres."""
        FURN = ("counter", "cabinet", "cab", "drawer", "island", "stove", "fridge",
                "sink", "dining", "housing", "stack", "wall", "stool",
                "washer", "oven", "microwave")
        m = self.env.sim.model; d = self.env.sim.data
        worst = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            p = ((m.geom_id2name(c.geom1) or "") + (m.geom_id2name(c.geom2) or "")).lower()
            if ("link0" in p or "link1" in p or "link2" in p) and \
               any(k in p for k in FURN):
                worst = min(worst, float(c.dist))
        return worst

    def _collect_base_geom_ids(self):
        """Collect the collision geometry IDs belonging to the mobile base."""
        m = self.env.sim.model
        prefix = None
        try:
            bc = self.env.robots[0].composite_controller.part_controllers["base"]
            jn = m.joint_id2name(int(bc.joint_index[0]))     # e.g. mobilebase0_joint_mobile_forward
            prefix = jn.split("_joint")[0]                   # -> mobilebase0
        except Exception:
            prefix = None
        ids = set()
        if prefix:
            for g in range(m.ngeom):
                gn = m.geom_id2name(g) or ""
                if gn.startswith(prefix):
                    ids.add(g)
        return ids

    def base_body_penetration(self, skip_inner=False):
        """Return the deepest signed base contact distance against furniture and walls."""
        if not self._base_geom_ids:
            return 0.0
        FURN = ("counter", "cabinet", "cab", "drawer", "island", "stove", "fridge",
                "sink", "dining", "housing", "stack", "wall", "stool",
                "washer", "oven", "microwave")
        m = self.env.sim.model; d = self.env.sim.data
        worst = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            b1, b2 = g1 in self._base_geom_ids, g2 in self._base_geom_ids
            if b1 ^ b2:
                other = g2 if b1 else g1
                on = (m.geom_id2name(other) or "").lower()
                if any(k in on for k in FURN):
                    if skip_inner and "inner_" in on:
                        continue
                    worst = min(worst, float(c.dist))
        return worst

    # ---- 底层 step: 世界系末端目标 + gripper, 旋到 base 系喂 OSC ----
    def _grip_yaw(self):
        """Return the finger closing axis in world XY, in degrees modulo 180."""
        d = self.env.sim.data
        v = d.get_body_xpos("gripper0_right_rightfinger") - d.get_body_xpos("gripper0_right_leftfinger")
        return np.degrees(np.arctan2(v[1], v[0]))

    def grip_tilt_deg(self):
        """Return the grip site's tilt from vertical in degrees."""
        R = np.array(self.env.sim.data.get_site_xmat("gripper0_right_grip_site"),
                     dtype=float).reshape(3, 3)
        return float(np.degrees(np.arccos(min(1.0, abs(float(R[2, 2]))))))

    def grip_ori_report(self):
        """Report grip tilt, deviation from the calibrated rest orientation, and finger yaw."""
        R = np.array(self.env.sim.data.get_site_xmat("gripper0_right_grip_site"),
                     dtype=float).reshape(3, 3)
        tilt = float(np.degrees(np.arccos(min(1.0, abs(float(R[2, 2]))))))
        rel = -1.0
        _rb = getattr(self, "_rest_R_base", None)
        if _rb is not None:
            _Re = (self._base_R() @ np.asarray(_rb, float)) @ R.T
            rel = float(np.degrees(np.arccos(
                np.clip((np.trace(_Re) - 1.0) * 0.5, -1.0, 1.0))))
        return tilt, rel, self._grip_yaw()

    def _carry_hold_offset(self, grip):
        """Capture the end-effector offset and orientation in the base frame for navigation."""
        if float(grip) <= 0.5:
            Rb0 = self._base_R()
            Rs0 = np.array(
                self.env.sim.data.get_site_xmat("gripper0_right_grip_site"),
                dtype=float).reshape(3, 3)
            return (Rb0.T @ (self.eef() - self.obj_pos("mobilebase0_base")),
                    Rb0.T @ Rs0)
        body = getattr(self, '_sticky_body', None)
        if body is not None:
            from .transport_hold import target
            return target(self, body)
        Rb = self._base_R()
        Rs = np.array(self.env.sim.data.get_site_xmat("gripper0_right_grip_site"),
                      dtype=float).reshape(3, 3)
        return (Rb.T @ (self.eef() - self.obj_pos("mobilebase0_base")), Rb.T @ Rs)

    def _carry_hold_act(self, act, off, ori_gain=1.0, max_err=1.5):
        """Set arm commands to track the stored pose as the base moves."""
        if off is None:
            return
        p_off, R_hold = off
        Rb = self._base_R()
        tgt_w = self.obj_pos("mobilebase0_base") + Rb @ np.asarray(p_off, float)
        act[self.a0:self.a0 + 3] = np.clip(self.gain * (Rb.T @ (tgt_w - self.eef())), -1, 1)
        if R_hold is None:
            return
        Rs = np.array(self.env.sim.data.get_site_xmat("gripper0_right_grip_site"),
                      dtype=float).reshape(3, 3)
        R_err = (Rb @ np.asarray(R_hold, float)) @ Rs.T
        ang = float(np.arccos(np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0)))
        if getattr(self, '_sticky_body', None) is not None:
            from .transport_hold import observe, limit_base_motion
            position_error = float(np.linalg.norm(tgt_w-self.eef()))
            observe(self, position_error, ang)
            limit_base_motion(self, act, position_error, ang)
        if ang < 1e-4 or ang > float(max_err):
            return
        axis = np.array([R_err[2, 1] - R_err[1, 2],
                         R_err[0, 2] - R_err[2, 0],
                         R_err[1, 0] - R_err[0, 1]], dtype=float) / (2.0 * np.sin(ang))
        act[self.a0 + 3:self.a0 + 6] = np.clip(ori_gain * (Rb.T @ (axis * ang)), -1, 1)


    @motion_phase
    def retreat_from_fixture(self, distance=0.20, max_steps=40, pen_grace=0, grip=1.0):
        """后退远离台面/家具。pen_grace: 碰撞检测宽限期(步数), 前N步不检查碰撞,
        允许机器人从已知碰撞状态中脱离(preopen退让时需要)。"""
        if pen_grace == 0 and os.environ.get('PAMM_COLLISION_NAV', '1') == '1':
            from .collision_nav import retreat_limit
            requested = float(distance)
            distance = retreat_limit(self, requested)
            if distance < requested-1e-6:
                print('    [retreat] 后方净空限制 %.3fm → %.3fm' % (requested, distance), flush=True)
            if distance <= 0:
                return
        start_xy = self.obj_pos("mobilebase0_base")[:2].copy()
        s, why = -1, "步数用尽"
        hold_off = self._carry_hold_offset(grip)
        for s in range(max_steps):
            act = np.zeros(self.dim)
            act[self.bb0] = -0.4  # 后退
            act[self.g0:self.g1] = grip  # Released-object withdrawal keeps fingers open.
            self._carry_hold_act(act, hold_off)
            self.env.step(act)
            self._post_step_sticky()
            if self.on_step is not None:
                self.on_step(act)
            if s >= pen_grace and self.base_body_penetration() < -0.01:
                why = "碰撞中断"
                break
            moved = float(np.linalg.norm(self.obj_pos("mobilebase0_base")[:2] - start_xy))
            if moved >= distance:
                why = "退够"
                break
            if s > 5 and moved < 0.01:  # 卡住就停
                why = "卡死"
                break
        if pen_grace > 0:
            print("    [retreat] %d 步 实退 %.3fm (目标 %.2fm) ⇒ %s"
                  % (s + 1, float(np.linalg.norm(
                      self.obj_pos("mobilebase0_base")[:2] - start_xy)), distance, why),
                  flush=True)

    def clear_initial_overlap(self, max_back=0.60, step=0.05, tol=-0.01):
        """Back the base out of initial overlap and return the distance and before/after penetrations."""
        d = self.env.sim.data
        pen0 = self.base_body_penetration(skip_inner=False)
        if pen0 >= tol:
            return 0.0, pen0, pen0
        worst, wpos = 0.0, None
        for i in range(int(d.ncon)):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            b1, b2 = g1 in self._base_geom_ids, g2 in self._base_geom_ids
            if not (b1 ^ b2):
                continue
            if float(c.dist) < worst:
                worst = float(c.dist)
                wpos = np.array(d.geom_xpos[g2 if b1 else g1], float)[:2].copy()
        if wpos is None:
            return 0.0, pen0, pen0
        here = self.obj_pos("mobilebase0_base")[:2].copy()
        away = here - wpos
        n = float(np.linalg.norm(away))
        away = away / n if n > 1e-6 else np.array([-1.0, 0.0])
        J = self._base_jac()
        best_q = (float(d.qpos[self.bf]), float(d.qpos[self.bs]))
        best_pen, best_mv, mv = pen0, 0.0, 0.0
        while mv < max_back - 1e-9:
            dq = np.linalg.lstsq(J, away * step, rcond=None)[0]
            d.qpos[self.bf] += float(dq[0])
            d.qpos[self.bs] += float(dq[1])
            self.env.sim.forward()
            mv += step
            pen = self.base_body_penetration(skip_inner=False)
            if pen > best_pen:
                best_pen, best_mv = pen, mv
                best_q = (float(d.qpos[self.bf]), float(d.qpos[self.bs]))
            if pen >= tol:
                break
        d.qpos[self.bf], d.qpos[self.bs] = best_q
        self.env.sim.forward()
        return best_mv, pen0, best_pen

    def carry_center(self, radius=0.40, max_steps=120, tol=0.05):
        """Bring the gripped object in front of the base at its current height."""
        if float(radius) <= 0.0:
            return
        bp = self.obj_pos("mobilebase0_base")
        tgt = bp + self._base_R() @ np.array([float(radius), 0.0, 0.0])
        tgt[2] = float(self.eef()[2])            # 高度不动
        self.reach(tgt, grip=1.0, max_steps=max_steps, tol=tol)

    def _ori_hold_inject(self, act):
        """Stabilize roll and pitch around the calibrated rest orientation."""
        try:
            _closed = float(act[self.g0]) > 0.5
        except Exception:
            return
        if _closed:
            # Carry control sets wrist orientation while holding an object.
            if (getattr(self, "_sticky_body", None) is not None
                    or self.gripper_holding_anything()):
                return
        _rb = getattr(self, "_rest_R_base", None)
        if _rb is None:
            return
        R = np.array(self.env.sim.data.get_site_xmat("gripper0_right_grip_site"),
                     dtype=float).reshape(3, 3)
        Re = (self._base_R() @ np.asarray(_rb, float)) @ R.T
        ang = float(np.arccos(np.clip((np.trace(Re) - 1.0) * 0.5, -1.0, 1.0)))
        if ang < 0.0524:            # 3 度死区
            return
        s = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0],
                      Re[1, 0] - Re[0, 1]], dtype=float)
        n = float(np.linalg.norm(s))
        if n < 1e-9:
            return
        v = self._base_R().T @ (s / n * ang)
        act[self.a0 + 3:self.a0 + 5] = np.clip(v[:2], -1, 1)

    def _step(self, world_target, grip):
        err = world_target - self.eef()
        delta = np.clip(self.gain * (self._base_R().T @ err), -1, 1)
        act = np.zeros(self.dim)
        act[self.a0:self.a0 + 3] = delta
        act[self.g0:self.g1] = grip
        self._ori_hold_inject(act)
        if self._hold_yaw is not None:
            e = ((self._hold_yaw - self._grip_yaw() + 90) % 180) - 90   # 最短角差 -90..90 deg
            act[self.a0 + 5] = float(np.clip(np.radians(e) * 2.0, -1, 1))
        self.env.step(act)
        self._post_step_sticky()
        if self.on_step is not None:
            self.on_step(act)
        return float(np.linalg.norm(err))

    def align_yaw(self, target_deg, hold_pos=None, steps=90, tol=1.5, grip=-1.0):
        """Align the finger axis to target_deg modulo 180 while holding the hand position."""
        hold_pos = self.eef().copy() if hold_pos is None else np.asarray(hold_pos, float)
        self._hold_yaw = None                       # 先关保持, 主动转向阶段用误差比例
        used = steps
        for t in range(steps):
            e = ((target_deg - self._grip_yaw() + 90) % 180) - 90
            if abs(e) < tol:
                used = t
                break
            perr = hold_pos - self.eef()
            act = np.zeros(self.dim)
            act[self.a0:self.a0 + 3] = np.clip(self.gain * (self._base_R().T @ perr), -1, 1)
            act[self.a0 + 5] = float(np.clip(np.radians(e) * 2.0, -1, 1))
            act[self.g0:self.g1] = grip
            self._ori_hold_inject(act)
            self.env.step(act)
            self._post_step_sticky()
            if self.on_step is not None:
                self.on_step(act)
        self._hold_yaw = float(target_deg)          # 之后 _step 维持
        return used

    def obj_short_axis_yaw(self, obj_body):
        """Estimate the short axis of the object's horizontal footprint in degrees modulo 180."""
        m, d = self.env.sim.model, self.env.sim.data
        name = obj_body[:-5] if obj_body.endswith("_main") else obj_body
        pts = []
        for g in range(m.ngeom):
            bn = m.body_id2name(m.geom_bodyid[g]) or ""
            if not bn.startswith(name):
                continue
            c = d.geom_xpos[g]
            R = d.geom_xmat[g].reshape(3, 3)
            s = m.geom_size[g]
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        pts.append(c + R @ (np.array([sx, sy, sz]) * s))
        if len(pts) < 2:
            return None
        pts = np.array(pts)[:, :2]
        _, _, Vt = np.linalg.svd(pts - pts.mean(0))
        short_dir = Vt[1]                            # 最小方差方向 = 短轴 → 夹爪对夹沿对齐它
        return float(np.degrees(np.arctan2(short_dir[1], short_dir[0])) % 180)

    # ---- 站位: 把底盘移到目标 xy 附近的 standoff 位(远则前往/近则后撤) ----
    def _base_jac(self):
        """Measure base translation in copied data without changing live solver state."""
        import mujoco
        model = self.env.sim.model
        probe = mujoco.MjData(model._model)
        base_id = model.body_name2id('mobilebase0_base')
        probe.qpos[:] = self.env.sim.data.qpos
        mujoco.mj_forward(model._model, probe)
        b0 = probe.xpos[base_id,:2].copy()
        eps = 0.1
        probe.qpos[self.bf] += eps
        mujoco.mj_forward(model._model, probe)
        bf = probe.xpos[base_id,:2].copy()
        probe.qpos[:] = self.env.sim.data.qpos
        probe.qpos[self.bs] += eps
        mujoco.mj_forward(model._model, probe)
        bs = probe.xpos[base_id,:2].copy()
        J = np.column_stack([(bf - b0) / eps, (bs - b0) / eps])   # 2x2: d(base_xy)/d(qf,qs)
        return J

    def face_target(self, target_xy, tol=0.08, max_steps=150, gain=3.0, grip=-1.0, pos_tol=0.03):
        """Turn the base toward a world XY target while tracking the arm pose."""
        target_xy = np.asarray(target_xy, dtype=float)
        if self.bb0 is None:
            for _ in range(8):
                base_xy = self.obj_pos("mobilebase0_base")[:2]
                R = self._base_R()
                rel = R.T @ np.append(target_xy - base_xy, 0.0)
                ang = np.arctan2(rel[1], rel[0])
                if abs(ang) < tol:
                    return float(ang)
                self.env.sim.data.qpos[self.byaw] += ang
                self.env.sim.forward()
            return float(ang)
        hold_xy = self.obj_pos("mobilebase0_base")[:2].copy()
        ang = 0.0
        hold_off = self._carry_hold_offset(grip)
        _ft_sig0 = self._door_state_sig()
        # Turn to the target heading.
        for _ in range(max_steps):
            base_xy = self.obj_pos("mobilebase0_base")[:2]
            R = self._base_R()
            rel = R.T @ np.append(target_xy - base_xy, 0.0)     # 目标在 base 系
            ang = float(np.arctan2(rel[1], rel[0]))
            if abs(ang) < tol:
                break
            act = np.zeros(self.dim)
            act[self.bb0 + 2] = float(np.clip(gain * ang, -1, 1))       # 只命令 yaw
            act[self.g0:self.g1] = grip
            self._carry_hold_act(act, hold_off)                          # 持物: 手臂随底盘保持位姿
            self.env.step(act)
            self._post_step_sticky()
            if self.on_step is not None:
                self.on_step(act)
        # Translate back to hold_xy at the new heading.
        for _ in range(max_steps):
            base_xy = self.obj_pos("mobilebase0_base")[:2]
            perr_w = hold_xy - base_xy
            if float(np.linalg.norm(perr_w)) < pos_tol:
                break
            R = self._base_R()
            perr_b = R.T @ np.append(perr_w, 0.0)               # 位置误差旋到 base 系
            act = np.zeros(self.dim)
            act[self.bb0] = float(np.clip(gain * perr_b[0], -1, 1))     # forward
            act[self.bb0 + 1] = float(np.clip(gain * perr_b[1], -1, 1)) # side
            act[self.g0:self.g1] = grip
            self._carry_hold_act(act, hold_off)                          # 持物: 手臂随底盘保持位姿
            self.env.step(act)
            self._post_step_sticky()
            if self.on_step is not None:
                self.on_step(act)
        try:
            _ft_sig1 = self._door_state_sig()
            if len(_ft_sig0) == len(_ft_sig1) and _ft_sig0:
                _ft_dd = [abs(float(a)) - abs(float(b))
                          for a, b in zip(_ft_sig0, _ft_sig1)]
                if _ft_dd and max(_ft_dd) > 0.05:
                    print("    [face] opening decreased by %.2f" % max(_ft_dd), flush=True)
        except Exception:
            pass
        return float(ang)

    @motion_phase
    def tuck_for_carry(self, lift=0.12, grip=1.0):
        """Lift the held object, retract the arm for travel, and return the horizontal reach."""
        _rad = 0.3
        if _rad <= 0.0:
            return -1.0
        _b0 = self.obj_pos("mobilebase0_base")[:2]
        _e0 = self.eef()
        _r0 = float(np.linalg.norm(_e0[:2] - _b0))
        if float(lift) > 1e-3:
            self.reach(np.array([_e0[0], _e0[1], _e0[2] + float(lift)]),
                       grip=grip, max_steps=60, tol=0.03)
        _b1 = self.obj_pos("mobilebase0_base")[:2]
        _e1 = self.eef()
        _v = _e1[:2] - _b1
        _d = float(np.linalg.norm(_v))
        if _d > _rad + 1e-3:
            _t = _b1 + _v / _d * _rad
            self.reach(np.array([_t[0], _t[1], _e1[2]]),
                       grip=grip, max_steps=90, tol=0.04)
        _e2 = self.eef()
        _r2 = float(np.linalg.norm(
            _e2[:2] - self.obj_pos("mobilebase0_base")[:2]))
        print("    [tuck] 收臂: 臂展 %.2f→%.2fm 高度 %.2f→%.2f 仍持物=%s"
              % (_r0, _r2, float(_e0[2]), float(_e2[2]),
                 self.gripper_holding_anything()), flush=True)
        return _r2

    def align_base(self, target_xy, standoff=0.30):
        """Face the target and position the base at the requested standoff."""
        target_xy = np.asarray(target_xy, dtype=float)
        self.face_target(target_xy)             # 先面向物体(关键: 解侧方够不到)
        base_xy = self.obj_pos("mobilebase0_base")[:2]
        d = base_xy - target_xy
        dn = np.linalg.norm(d)
        goal_xy = target_xy + (d / dn * standoff if dn > 1e-6 else np.array([standoff, 0.0]))
        J = self._base_jac()
        try:
            dq = np.linalg.solve(J, goal_xy - base_xy)
        except np.linalg.LinAlgError:
            dq = np.linalg.lstsq(J, goal_xy - base_xy, rcond=None)[0]
        dq = np.clip(dq, -3.0, 3.0)   # 防越界
        self.env.sim.data.qpos[self.bf] += dq[0]
        self.env.sim.data.qpos[self.bs] += dq[1]
        self.env.sim.forward()
        self.face_target(target_xy)             # 平移改变了几何 → 再面向一次(物体落正前)
        self.reset_arm()                        # 恢复舒展手臂构型(解大转角后 descend 垂直够不到)
        # 返回物体在 base 系的位置(x前 y左): |y|应小(正前), x应≈standoff
        R = self._base_R()
        rel = R.T @ np.append(target_xy - self.obj_pos("mobilebase0_base")[:2], 0.0)
        return float(rel[0]), float(rel[1])

    def _creep_forward(self, dist, grip=-1.0, pen_tol=-0.012, speed=0.6, max_steps=240,
                       relative_gates=False):
        """Drive forward along the current heading and stop on increasing penetration."""
        if self.bb0 is None:
            return 0.0
        if os.environ.get('PAMM_COLLISION_NAV', '0') == '1':
            from .collision_nav import forward_limit
            requested = float(dist)
            dist = forward_limit(self, requested)
            self.last_approach_clearance = dict(requested=requested, allowed=dist,
                                                reason='swept_collision_clearance')
            if dist <= 0.:
                return 0.0
        start = self.obj_pos("mobilebase0_base")[:2].copy()
        moved = 0.0
        # Capture the grip offset before driving.
        hold_off = self._carry_hold_offset(grip)
        shoulder_gate = min(pen_tol, float(self.base_penetration()) - .02) if relative_gates else pen_tol
        body_gate = min(pen_tol, float(self.base_body_penetration()) - .02) if relative_gates else pen_tol
        for _ in range(max_steps):
            moved = float(np.linalg.norm(self.obj_pos("mobilebase0_base")[:2] - start))
            if moved >= dist:
                break
            if self.base_penetration() < shoulder_gate or self.base_body_penetration() < body_gate:
                for _ in range(15):                      # 反向退一小段(≈5cm)后停
                    act = np.zeros(self.dim)
                    act[self.bb0] = -speed
                    act[self.g0:self.g1] = grip
                    self.env.step(act)
                    self._post_step_sticky()
                    if self.on_step is not None:
                        self.on_step(act)
                break
            act = np.zeros(self.dim)
            act[self.bb0] = speed
            act[self.g0:self.g1] = grip                  # 持物全程合爪
            self._carry_hold_act(act, hold_off)          # 持物: 手臂随底盘保持位姿
            self.env.step(act)
            self._post_step_sticky()
            if self.on_step is not None:
                self.on_step(act)
        return float(np.linalg.norm(self.obj_pos("mobilebase0_base")[:2] - start))

    @motion_phase
    def approach_clean(self, target_xy, max_adv=0.35, step=0.05, pen_tol=-0.012, hold=False, min_dist=0.32):
        """Approach the target in short increments, checking base and shoulder clearance."""
        grip = 1.0 if hold else -1.0
        target_xy = np.asarray(target_xy, dtype=float)
        self.face_target(target_xy, grip=grip)
        if not hold:
            self.reset_arm()
            bxy = self.obj_pos("mobilebase0_base")[:2]
            need = min(max_adv, max(0.0, float(np.linalg.norm(target_xy - bxy)) - min_dist))
            if need > 1e-3:
                self._creep_forward(need, grip=grip, pen_tol=pen_tol, relative_gates=True)
            self.face_target(target_xy, grip=grip)
            self._last_reset_ok = bool(self.reset_arm())
            rel = self._base_R().T @ np.append(target_xy - self.obj_pos("mobilebase0_base")[:2], 0.0)
            return float(rel[0]), float(rel[1]), self.base_penetration()
        if hold and self.bb0 is not None:
            # Use wheel commands to carry the held object with the base.
            bxy0 = self.obj_pos("mobilebase0_base")[:2]
            need = min(max_adv, max(0.0, float(np.linalg.norm(target_xy - bxy0)) - 0.32))
            if need > 1e-3:
                self._creep_forward(need, grip=grip, pen_tol=pen_tol)
            self.face_target(target_xy, grip=grip)
            R = self._base_R()
            rel = R.T @ np.append(target_xy - self.obj_pos("mobilebase0_base")[:2], 0.0)
            return float(rel[0]), float(rel[1]), self.base_penetration()
        adv = 0.0
        # Measure added penetration relative to the starting stance.
        _g_sh = min(pen_tol, float(self.base_penetration()) - 0.02)
        _g_bd = min(pen_tol, float(self.base_body_penetration()) - 0.02)
        prev_qf = float(self.env.sim.data.qpos[self.bf])
        prev_qs = float(self.env.sim.data.qpos[self.bs])
        while adv < max_adv:
            bxy = self.obj_pos("mobilebase0_base")[:2]
            toward = target_xy - bxy
            dist = np.linalg.norm(toward)
            if dist < min_dist:                  # 已够近(min_dist 由调用方指定: pick 0.40 避死区, place 0.32 贴容器)
                break
            toward = toward / (dist + 1e-9)
            J = self._base_jac()
            dq = np.linalg.lstsq(J, toward * step, rcond=None)[0]
            prev_qf = float(self.env.sim.data.qpos[self.bf])
            prev_qs = float(self.env.sim.data.qpos[self.bs])
            self.env.sim.data.qpos[self.bf] += dq[0]
            self.env.sim.data.qpos[self.bs] += dq[1]
            self.env.sim.forward()
            if self.base_penetration() < _g_sh or self.base_body_penetration() < _g_bd:
                # Back away from the contact before stopping.
                self.env.sim.data.qpos[self.bf] = prev_qf
                self.env.sim.data.qpos[self.bs] = prev_qs
                self.env.sim.forward()
                break
            adv += step
        self.face_target(target_xy, grip=grip)
        if not hold:
            self._last_reset_ok = bool(self.reset_arm())
        R = self._base_R()
        rel = R.T @ np.append(target_xy - self.obj_pos("mobilebase0_base")[:2], 0.0)
        return float(rel[0]), float(rel[1]), self.base_penetration()

    # ---- 运动原语 ----
    @motion_phase
    def reach(self, world_target, grip=-1.0, max_steps=120, tol=0.02):
        for t in range(max_steps):
            if self._step(world_target, grip) < tol:
                return True, t + 1
        return False, max_steps

    def _descend_saturating(self, world_target, obj_body, max_steps=180, tol=0.012,
                            stall_steps=25, stall_eps=0.0015, drift_tol=0.05):
        """Stop descent on vertical saturation or excessive lateral drift from the object."""
        world_target = np.asarray(world_target, float)
        last_z, stall = self.eef()[2], 0
        for t in range(max_steps):
            err = float(np.linalg.norm(world_target - self.eef()))
            if err < tol:
                return "reached", err
            self._step(world_target, -1.0)
            z = self.eef()[2]
            if abs(z - last_z) < stall_eps:          # 竖直几乎不动 = 抵台面/关节受限
                stall += 1
                if stall >= stall_steps:
                    return "saturated", err
            else:
                stall = 0
            last_z = z
            _dz_tgt = abs(float(z) - float(world_target[2]))
            _dtol = drift_tol if _dz_tgt <= 0.06 else max(drift_tol, 0.12)
            if float(np.linalg.norm((self.eef() - self.obj_pos(obj_body))[:2])) > _dtol:
                return "drifted", err                # 已横向偏出 → 停, 交给上层重新对中
        return "maxsteps", err

    def descend_to(self, obj_body, grip=-1.0, drop=0.01, max_steps=100):
        """下压到物体(略低确保接触)。返回是否接近(水平差<3cm)。"""
        op = self.obj_pos(obj_body)
        self.reach(op + np.array([0, 0, drop]), grip=grip, max_steps=max_steps, tol=0.015)
        return float(np.linalg.norm((self.eef() - op)[:2])) < 0.03

    def close_gripper(self, steps=30):
        anchor = self.eef().copy()
        for _ in range(steps):
            self._step(anchor, grip=1.0)

    def open_gripper(self, steps=20):
        if getattr(self, 'grasp_attachment_mode', 'position') == 'weld':
            from .grasp_constraint import release
            release(self.env.sim)
        self._sticky_body = None
        self._sticky_grasp = None
        self._transport_anchor = None
        anchor = self.eef().copy()
        for _ in range(steps):
            self._step(anchor, grip=-1.0)

    def _is_toppled(self, obj_body, thresh_deg=50.0):
        """物体是否倒伏: body 局部 z 轴与世界竖直的夹角 > 阈值(直立资产倒下后其 z 轴转向水平)。"""
        R = np.array(self.env.sim.data.get_body_xmat(obj_body), float).reshape(3, 3)
        upz = abs(float(R[2, 2]))
        return np.degrees(np.arccos(np.clip(upz, 0.0, 1.0))) > thresh_deg

    def _obj_z_abs(self, obj_body):
        """物体当前竖直范围的世界坐标系上下界 (lo, hi)。"""
        lo_rel, hi_rel = self._obj_z_range(obj_body)
        oz = float(self.obj_pos(obj_body)[2])
        return oz + lo_rel, oz + hi_rel

    def _palm_clearance(self, fallback=0.05):
        """Return the vertical clearance from the grip site to the palm, in metres."""
        try:
            d, m = self.env.sim.data, self.env.sim.model
            gs = float(d.get_site_xpos("gripper0_right_grip_site")[2])
            lo = None
            for g in range(m.ngeom):
                gn = m.geom_id2name(g) or ""
                if "hand" not in gn or "gripper" not in gn:
                    continue
                gz = float(d.geom_xpos[g][2])
                hz = float((np.abs(np.array(d.geom_xmat[g], float).reshape(3, 3))
                            @ np.array(m.geom_size[g], float))[2])
                z = gz - hz
                lo = z if lo is None else min(lo, z)
            if lo is None:
                return float(fallback)
            return max(0.0, float(lo - gs))
        except Exception:
            return float(fallback)

    def lift(self, ref_xy_z, height=0.10, max_steps=100,
             stall_steps=20, stall_eps=0.0015, relief=0.05):
        """Lift toward the target height, stopping when upward motion stalls."""
        # Start the lift above the higher of the reference and current hand positions.
        _z0 = float(self.eef()[2])
        target = np.array([ref_xy_z[0], ref_xy_z[1],
                           max(float(ref_xy_z[2]), _z0) + height])
        last_z, stall, peak_z = self.eef()[2], 0, self.eef()[2]
        for _ in range(max_steps):
            if self._step(target, 1.0) < 0.03:
                return
            z = self.eef()[2]
            peak_z = max(peak_z, z)
            if abs(z - last_z) < stall_eps:          # 竖直几乎不动 = 被上方挡住
                stall += 1
                if stall >= stall_steps:
                    # Use the starting hand height as the lower bound.
                    relief_z = max(_z0 + 0.03, peak_z - relief)
                    self.reach(np.array([ref_xy_z[0], ref_xy_z[1], relief_z]),
                               grip=1.0, max_steps=30, tol=0.02)
                    return
            else:
                stall = 0
            last_z = z

    # Base navigation
    def _base_bearing(self, target_xy):
        """Return bearing in radians and planar distance in metres."""
        base_xy = self.obj_pos("mobilebase0_base")[:2]
        R = self._base_R()
        rel = R.T @ np.append(np.asarray(target_xy, float) - base_xy, 0.0)  # base 系
        return float(np.arctan2(rel[1], rel[0])), float(np.linalg.norm(rel[:2]))

    def drive_base_to(self, target_xy, tol=0.05, max_steps=500, face=True, gain=3.0, grip=-1.0):
        """Drive the base to a world XY waypoint, controlling heading and translation separately."""
        if self.bb0 is None:
            return False, 0.0
        target_xy = np.asarray(target_xy, dtype=float)
        # Settle the arm before capturing its base-relative travel pose.
        if float(grip) <= 0.5:
            _prt, _prr, _ = self.grip_ori_report()
            _prth = 15.0
            if _prr < 0.0 or _prr > _prth:
                _prok = self.reset_arm()
                _prt2, _prr2, _ = self.grip_ori_report()
                print("    [nav-前复位] 相对锚%.0f度(阈值%.0f) ⇒ 复位返回%s"
                      " ⇒ 相对锚%.0f度 tilt %.0f→%.0f"
                      % (_prr, _prth, _prok, _prr2, _prt, _prt2), flush=True)
                self._nav_pre_reset_ok = bool(_prok)
        _nvR0 = self._base_R()
        _nvrel0 = _nvR0.T @ (self.eef() - self.obj_pos("mobilebase0_base"))
        _nvq0 = np.array([float(self.env.sim.data.qpos[a]) for a in self.arm_adr],
                         dtype=float)
        _nvy0 = float(np.degrees(np.arctan2(_nvR0[1, 0], _nvR0[0, 0])))
        if face:
            self.face_target(target_xy, grip=grip)
        _nvR1 = self._base_R()
        _nvrel1 = _nvR1.T @ (self.eef() - self.obj_pos("mobilebase0_base"))
        _nvq1 = np.array([float(self.env.sim.data.qpos[a]) for a in self.arm_adr],
                         dtype=float)
        _nvy1 = float(np.degrees(np.arctan2(_nvR1[1, 0], _nvR1[0, 0])))
        _nvdy = ((_nvy1 - _nvy0 + 180.0) % 360.0) - 180.0
        _nvdr = float(np.linalg.norm(_nvrel1 - _nvrel0))
        _nvdq = float(np.degrees(np.abs(_nvq1 - _nvq0).max()))
        if abs(_nvdy) > 5.0 or _nvdr > 0.05:
            _nvt, _nva, _ = self.grip_ori_report()
            print("    [nav-漂移] 转向%.0f度 ⇒ 末端底盘系漂%.3fm 关节最大变%.0f度"
                  " tilt=%.0f 相对锚=%.0f 持物=%s"
                  % (_nvdy, _nvdr, _nvdq, _nvt, _nva, float(grip) > 0.5),
                  flush=True)
        travel = 0.0
        prev = self.obj_pos("mobilebase0_base")[:2].copy()
        recent = []
        line_start = prev.copy()
        hold_off = self._carry_hold_offset(grip)
        # A stance may already touch furniture. Monitor the change in penetration from that stance.
        _pen0 = float(self.base_body_penetration())
        _pen_gate = min(-0.012, _pen0 - 0.02)
        if _pen0 < -0.012:
            print("    [drive] 起点已重叠 pen0=%.3f ⇒ 穿透闸放宽到 %.3f(只禁加深)"
                  % (_pen0, _pen_gate), flush=True)
        _why, _pen_hit = "步数用尽", 0.0
        import os as _os_d
        _ff_cap = 0.75
        _pen_last, _ff_n = _pen0, 0
        for step in range(max_steps):
            base_xy = self.obj_pos("mobilebase0_base")[:2]
            perr_w = target_xy - base_xy
            if float(np.linalg.norm(perr_w)) < tol:
                _why = "到位"
                type(self)._drive_arrive = getattr(type(self), "_drive_arrive", 0) + 1
                break
            R = self._base_R()
            perr_b = R.T @ np.append(perr_w, 0.0)
            act = np.zeros(self.dim)
            _c2 = np.array([gain * float(perr_b[0]), gain * float(perr_b[1])], float)
            if (_os_d.environ.get('PAMM_COLLISION_NAV','0') == '1' and
                    _os_d.environ.get('PAMM_NAV_LINE_TRACKING','0') == '1'):
                from .base_tracking import line_command
                world_command=line_command(line_start,target_xy,base_xy,gain,.60)
                _c2=(R.T @ np.r_[world_command,0.])[:2]
            _cn = float(np.linalg.norm(_c2))
            if (_ff_cap > 0.0 and 1e-6 < _cn < _ff_cap and len(recent) >= 8
                    and float(np.linalg.norm(recent[-1] - recent[-8])) < 0.008
                    and _pen_last >= _pen_gate + 0.01):
                _c2 = _c2 * (_ff_cap / _cn)
                _ff_n += 1
            limit = .60 if _os_d.environ.get("PAMM_COLLISION_NAV", "0") == "1" else 1.
            if _os_d.environ.get("PAMM_COLLISION_NAV", "0") == "1":
                # Scale both channels together to preserve the planned direction.
                _c2 *= min(1., limit / max(float(np.max(np.abs(_c2))), 1e-12))
            act[self.bb0] = float(np.clip(_c2[0], -limit, limit))
            act[self.bb0 + 1] = float(np.clip(_c2[1], -limit, limit))
            act[self.g0:self.g1] = grip
            self._carry_hold_act(act, hold_off)                           # 持物: 手臂随底盘保持位姿
            self.env.step(act)
            self._post_step_sticky()
            if self.on_step is not None:
                self.on_step(act)
            _pen_now = float(self.base_body_penetration())
            _pen_last = _pen_now
            if _pen_now < _pen_gate:
                _why, _pen_hit = "碰撞闸", _pen_now
                for _ in range(12):
                    a2 = np.zeros(self.dim)
                    a2[self.bb0] = -0.4
                    a2[self.g0:self.g1] = grip
                    self.env.step(a2)
                    self._post_step_sticky()
                    if self.on_step is not None:
                        self.on_step(a2)
                break
            moved = self.obj_pos("mobilebase0_base")[:2]
            d = float(np.linalg.norm(moved - prev)); travel += d; prev = moved.copy()
            recent.append(moved.copy()); recent = recent[-20:]
            # Net displacement detects a base oscillating in place.
            if step > 20 and float(np.linalg.norm(recent[-1] - recent[0])) < 0.02:
                _why = "卡死"
                break
        if face:
            self.face_target(target_xy, grip=grip)
        final = self.obj_pos("mobilebase0_base")[:2]
        _resid = float(np.linalg.norm(final - target_xy))
        if _why != "到位":
            print("    [drive] 退出=%s 残差%.3f 行程%.3f 触发穿透%.4f 当前穿透%.4f"
                  " (闸%.4f 起点%.4f 到位累计%d 前馈%d)"
                  % (_why, _resid, travel, _pen_hit,
                     float(self.base_body_penetration()), _pen_gate, _pen0,
                     getattr(type(self), "_drive_arrive", 0), _ff_n), flush=True)
        return _resid < tol * 3, travel

    # A* navigation grid (metres)
    _NAV_RES = 0.20
    _NAV_INFLATE = 0.20
    _NAV_MARGIN = 1.5       # 栅格边界超出 fixture 范围的余量(m)

    def _door_state_sig(self):
        """Return the quantized door and drawer positions used in the grid cache key."""
        m, d = self.env.sim.model, self.env.sim.data
        vals = []
        for j in range(m.njnt):
            jn = (m.joint_id2name(j) or "").lower()
            _rob = jn.startswith(("robot", "mobilebase", "gripper"))
            if (not _rob) and ("door" in jn or "hinge" in jn or "drawer" in jn
                               or int(m.jnt_type[j]) == 2):
                vals.append(round(float(d.qpos[int(m.jnt_qposadr[j])]), 1))
        return tuple(vals)

    def _build_nav_grid(self, inflate=None):
        """Build the XY occupancy grid from fixture footprints and moving geometry, with base
        clearance.
        """
        inf = float(self._NAV_INFLATE if inflate is None else inflate)
        sig = (self._door_state_sig(), round(inf, 3))
        _cache = getattr(self, "_nav_grid_cache", None)
        if isinstance(_cache, dict) and sig in _cache:
            self._nav_soft_last = getattr(self, "_nav_soft_cache", {}).get(sig)
            return _cache[sig]
        import robocasa.utils.object_utils as OU
        CKW = ("counter", "island", "cabinet", "drawer", "stove", "fridge",
               "sink", "dining", "housing", "stack", "wall", "stool",
               "washer", "oven", "microwave")
        m = self.env.sim.model
        # 确定工作空间边界(所有 fixture 位置 + 余量)
        pts = []
        for nm, fx in self.env.fixtures.items():
            try:
                pts.append(np.array(fx.pos[:2], dtype=float))
            except Exception:
                pass
        pts.append(self.obj_pos("mobilebase0_base")[:2])
        pts = np.array(pts)
        lo = pts.min(0) - self._NAV_MARGIN
        hi = pts.max(0) + self._NAV_MARGIN
        res = self._NAV_RES
        nx = int(np.ceil((hi[0] - lo[0]) / res))
        ny = int(np.ceil((hi[1] - lo[1]) / res))
        # 标记占据(在 container fixture 内)
        containers = [(nm, fx) for nm, fx in self.env.fixtures.items()
                      if any(k in type(fx).__name__.lower() or k in nm.lower() for k in CKW)]
        # Cache static footprints separately from moving geometry.
        _skey = (id(m), tuple(np.round(lo, 6)), nx, ny, float(res),
                 tuple((nm, tuple(np.round(np.asarray(fx.pos, float), 5)),
                        tuple(np.round(np.asarray(getattr(fx, "size", ()), float), 5))) for nm, fx in containers))
        _static = _STATIC_FIXTURE_GRIDS.get(_skey)
        if _static is None:
            grid = np.zeros((ny, nx), dtype=bool)
            for iy in range(ny):
                wy = lo[1] + (iy + 0.5) * res
                for ix in range(nx):
                    wx = lo[0] + (ix + 0.5) * res
                    for _, fx in containers:
                        try:
                            if OU.point_in_fixture(point=[wx, wy, 1.0], fixture=fx, only_2d=True):
                                grid[iy, ix] = True; break
                        except Exception:
                            pass
            if len(_STATIC_FIXTURE_GRIDS) > 64:
                _STATIC_FIXTURE_GRIDS.clear()
            _STATIC_FIXTURE_GRIDS[_skey] = grid.copy()
        else:
            grid = _static.copy()
        # Rasterize the moving panels at their current joint positions.
        d = self.env.sim.data
        for g in range(m.ngeom):
            gn = (m.geom_id2name(g) or "").lower()
            if gn.startswith(("robot", "mobilebase", "gripper")):
                continue
            if not ("door" in gn or "inner" in gn):
                continue
            if int(m.geom_type[g]) != 6:          # 只处理 box(门板/托盘壁); mesh 无解析尺寸
                continue
            gp = np.array(d.geom_xpos[g], dtype=float)
            Rg = np.array(d.geom_xmat[g], dtype=float).reshape(3, 3)
            half = np.abs(Rg[:2, :]) @ np.abs(np.array(m.geom_size[g], dtype=float))
            i0 = int(np.floor((gp[0] - half[0] - lo[0]) / res))
            i1 = int(np.ceil((gp[0] + half[0] - lo[0]) / res))
            j0 = int(np.floor((gp[1] - half[1] - lo[1]) / res))
            j1 = int(np.ceil((gp[1] + half[1] - lo[1]) / res))
            grid[max(0, j0):min(ny, j1 + 1), max(0, i0):min(nx, i1 + 1)] = True
        # 膨胀障碍(配置空间: 底盘半径+clearance)
        ic = int(np.ceil(inf / res))
        if ic > 0:
            inflated = grid.copy()
            for iy in range(ny):
                for ix in range(nx):
                    if grid[iy, ix]:
                        inflated[max(0, iy - ic):min(ny, iy + ic + 1),
                                 max(0, ix - ic):min(nx, ix + ic + 1)] = True
            grid = inflated
        # Penalize routes through the approach space in front of an open drawer.
        _soft = np.zeros((ny, nx), dtype=float)
        for _nm2, _fx2 in self.env.fixtures.items():
            try:
                if self.slide_open_frac(_fx2) < 0.25:
                    continue
                _pull, _aabb, _cctr = self._slide_pull_dir(_fx2)
            except Exception:
                continue
            if _pull is None or _aabb is None:
                continue
            _lo2, _hi2 = _aabb
            _corners = np.array([[x, y] for x in (_lo2[0], _hi2[0])
                                 for y in (_lo2[1], _hi2[1])], float)
            _apex = _corners[int(np.argmax(_corners @ _pull))] + _pull * 0.10
            _axc = int(np.clip((_apex[0] - lo[0]) / res, 0, nx - 1))
            _ayc = int(np.clip((_apex[1] - lo[1]) / res, 0, ny - 1))
            _lat = np.array([-_pull[1], _pull[0]])
            for _k in range(1, 7):
                _w = 4.0 * (1.0 - _k / 7.0)
                for _j in range(-_k, _k + 1):
                    _qx = _axc + int(round(_pull[0] * _k + _lat[0] * _j))
                    _qy = _ayc + int(round(_pull[1] * _k + _lat[1] * _j))
                    if 0 <= _qy < ny and 0 <= _qx < nx and not grid[_qy, _qx]:
                        _soft[_qy, _qx] = max(_soft[_qy, _qx], _w)
        _scl = getattr(self, "_nav_soft_cache", None)
        if not isinstance(_scl, dict):
            _scl = {}
            self._nav_soft_cache = _scl
        _scl[sig] = _soft
        self._nav_soft_last = _soft
        if not isinstance(_cache, dict):
            _cache = {}
        _cache[sig] = (grid, lo, res, nx, ny)      # 键含膨胀值 ⇒ 门一开合或换膨胀自动重建
        self._nav_grid_cache = _cache
        return _cache[sig]

    def _plan_path_astar(self, start_xy, goal_xy, inflate=None, clear_k=1):
        """Return world XY waypoints for an eight-connected A* route, or None when disconnected."""
        import heapq
        grid, lo, res, nx, ny = self._build_nav_grid(inflate)
        grid = grid.copy()
        _soft = getattr(self, "_nav_soft_last", None)
        if _soft is not None and _soft.shape != grid.shape:
            _soft = None
        _si = int(np.clip((start_xy[0] - lo[0]) / res, 0, nx - 1))
        _sj = int(np.clip((start_xy[1] - lo[1]) / res, 0, ny - 1))
        # Clear endpoints on a copy so each query retains the cached obstacle map.
        _ck = int(max(1, clear_k))
        grid[max(0, _sj - _ck):min(ny, _sj + _ck + 1),
             max(0, _si - _ck):min(nx, _si + _ck + 1)] = False
        _gi = int(np.clip((goal_xy[0] - lo[0]) / res, 0, nx - 1))
        _gj = int(np.clip((goal_xy[1] - lo[1]) / res, 0, ny - 1))
        grid[max(0, _gj - _ck):min(ny, _gj + _ck + 1),
             max(0, _gi - _ck):min(nx, _gi + _ck + 1)] = False

        def w2g(xy):
            return int(np.clip((xy[0] - lo[0]) / res, 0, nx - 1)), int(np.clip((xy[1] - lo[1]) / res, 0, ny - 1))
        def g2w(ix, iy):
            return np.array([lo[0] + (ix + 0.5) * res, lo[1] + (iy + 0.5) * res])
        def free_near(gx, gy):
            if not grid[gy, gx]:
                return gx, gy
            for r in range(1, 25):
                for dy in range(-r, r + 1):
                    for dx in range(-r, r + 1):
                        ni, nj = gx + dx, gy + dy
                        if 0 <= ni < nx and 0 <= nj < ny and not grid[nj, ni]:
                            return ni, nj
            return gx, gy

        sx, sy = free_near(*w2g(start_xy))
        gx, gy = free_near(*w2g(goal_xy))
        if sx == gx and sy == gy:
            return [np.asarray(goal_xy, float)]
        # Penalize free cells near obstacles according to their grid distance.
        from collections import deque
        _dist_to_obs = np.full((ny, nx), 999, dtype=np.int32)
        _q_obs = deque()
        for _iy in range(ny):
            for _ix in range(nx):
                if grid[_iy, _ix]:
                    _dist_to_obs[_iy, _ix] = 0
                    _q_obs.append((_ix, _iy))
        while _q_obs:
            _qx, _qy = _q_obs.popleft()
            _cur_d = _dist_to_obs[_qy, _qx]
            if _cur_d >= 3:
                continue
            for _dx, _dy in ((-1,0), (1,0), (0,-1), (0,1)):
                _nnx, _nny = _qx + _dx, _qy + _dy
                if 0 <= _nnx < nx and 0 <= _nny < ny and _dist_to_obs[_nny, _nnx] > _cur_d + 1:
                    _dist_to_obs[_nny, _nnx] = _cur_d + 1
                    _q_obs.append((_nnx, _nny))

        DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        COSTS = [1.0, 1.0, 1.0, 1.0, 1.414, 1.414, 1.414, 1.414]
        dist = np.full((ny, nx), np.inf)
        dist[sy, sx] = 0.0
        prev = np.full((ny, nx, 2), -1, dtype=np.int32)
        heap = [(0.0, 0.0, sx, sy)]      # (f=g+h, g, x, y): 必须同时带纯代价 g
        while heap:
            f, g, cx, cy = heapq.heappop(heap)
            if cx == gx and cy == gy:
                break
            if g > dist[cy, cx] + 1e-9:
                continue
            for (dx, dy), cost in zip(DIRS, COSTS):
                nx2, ny2 = cx + dx, cy + dy
                if 0 <= nx2 < nx and 0 <= ny2 < ny and not grid[ny2, nx2]:
                    # 距障碍 1 格惩罚 +1.0, 2 格 +0.5, 3 格 +0.2, >=4 格无额外代价
                    _d_obs = _dist_to_obs[ny2, nx2]
                    _obs_penalty = 1.0 + (1.2 if _d_obs <= 1 else (0.6 if _d_obs == 2 else (0.2 if _d_obs == 3 else 0.0)))
                    nd = dist[cy, cx] + cost * _obs_penalty + (
                        _soft[ny2, nx2] if _soft is not None else 0.0)
                    if nd < dist[ny2, nx2]:
                        dist[ny2, nx2] = nd
                        prev[ny2, nx2] = [cx, cy]
                        h = (abs(nx2 - gx) + abs(ny2 - gy)) * 0.9
                        heapq.heappush(heap, (nd + h, nd, nx2, ny2))
        if dist[gy, gx] == np.inf:
            self._astar_reach = (int(np.isfinite(dist).sum()), int((~grid).sum()))
            return None  # 无路径(极端紧凑布局, 物理上无法到达)
        # 路径重建
        path = []
        cx, cy = gx, gy
        while not (cx == sx and cy == sy):
            path.append(g2w(cx, cy))
            px, py = int(prev[cy, cx, 0]), int(prev[cy, cx, 1])
            cx, cy = px, py
        path.reverse()
        # 简化: 仅保留方向变化>18°的转点 + 目标
        if len(path) <= 2:
            return [np.asarray(goal_xy, float)]
        simplified = []
        for i in range(1, len(path) - 1):
            d0 = path[i] - path[i - 1]
            d1 = path[i + 1] - path[i]
            n0, n1 = np.linalg.norm(d0), np.linalg.norm(d1)
            if n0 > 1e-6 and n1 > 1e-6:
                cos = np.dot(d0, d1) / (n0 * n1)
                if cos < 0.95:  # >~18° 方向变化
                    simplified.append(path[i])
        simplified.append(np.asarray(goal_xy, float))  # 最终目标用精确坐标
        return simplified if simplified else [np.asarray(goal_xy, float)]

    def _free_stand_near(self, target_xy, radii=(0.45, 0.55, 0.65, 0.75, 0.85),
                         n_ang=24, clearance=-0.10, side_cos=0.2):
        """Search for a reachable base stance around the target."""
        target_xy = np.asarray(target_xy, dtype=float)
        import os as _os_s
        if _os_s.environ.get("PAMM_COLLISION_NAV", "0") == "1":
            from .scene_placement import LayoutSampler
            poses = LayoutSampler(self.env, self, []).stands(np.asarray(target_xy),
                radii=tuple(r for r in radii if r <= .80))
            return poses[0] if poses else None
        _cl_env = None
        if _cl_env:
            clearance = float(_cl_env)
        here = self.obj_pos("mobilebase0_base")[:2].copy()
        side = here - target_xy
        sn = float(np.linalg.norm(side))
        side = side / sn if sn > 1e-6 else np.array([1.0, 0.0])
        d = self.env.sim.data
        qf0, qs0 = float(d.qpos[self.bf]), float(d.qpos[self.bs])
        J = self._base_jac()
        _st = {"n": 0, "pen": 0, "land": 0, "best": -9.99}
        def _scan(min_cos, skip_inner=True):
            for r in radii:
                for k in range(n_ang):
                    a = 2.0 * np.pi * k / n_ang
                    u = np.array([np.cos(a), np.sin(a)])
                    if float(np.dot(u, side)) < min_cos:  # 背面/侧后方跳过(min_cos=-1 ⇒ 全向)
                        continue
                    p = target_xy + r * u
                    dq = np.clip(np.linalg.lstsq(J, p - here, rcond=None)[0], -5.0, 5.0)
                    d.qpos[self.bf] = qf0 + dq[0]
                    d.qpos[self.bs] = qs0 + dq[1]
                    self.env.sim.forward()
                    pen = self.base_body_penetration(skip_inner=skip_inner)
                    got = self.obj_pos("mobilebase0_base")[:2].copy()
                    d.qpos[self.bf], d.qpos[self.bs] = qf0, qs0
                    self.env.sim.forward()                # 恢复(只读探测)
                    _lerr = float(np.linalg.norm(got - p))
                    _st["n"] += 1
                    _st["best"] = max(_st["best"], float(pen))
                    if pen < clearance:
                        _st["pen"] += 1
                    elif _lerr >= 0.15:
                        _st["land"] += 1
                    if pen >= clearance and _lerr < 0.15:
                        return p
            return None

        # Widen the angular search when the preferred side has no free stance.
        for _lv, (_mc, _si) in enumerate(
                ((side_cos, False), (-1.0, False), (side_cos, True), (-1.0, True))):
            p = _scan(_mc, _si)
            if p is not None:
                if _si:
                    print("    [stand] 托盘候选站位(第%d级 min_cos=%.1f) 半径%.2fm"
                          " ⇒ 该站位可能落在伸出的托盘里"
                          % (_lv + 1, _mc,
                             float(np.linalg.norm(np.asarray(p, float) - target_xy))),
                          flush=True)
                _rsel = float(np.linalg.norm(np.asarray(p, float) - target_xy))
                if _rsel > 0.55:
                    print("    [stand] 选中半径 %.2fm(探%d 穿透否决%d 落位否决%d"
                          " 最好穿透%.4f 判据>=%.3f)"
                          % (_rsel, _st["n"], _st["pen"], _st["land"], _st["best"],
                             clearance), flush=True)
                return p
        print("    [stand] 无候选: 探%d个 穿透否决%d 落位否决%d 最好穿透%.4f (判据>=%.3f)"
              % (_st["n"], _st["pen"], _st["land"], _st["best"], clearance), flush=True)
        return None

    def _slide_pull_dir(self, fixture):
        """Return the drawer's outward unit vector, moving geometry bounds and live centre."""
        regs = live_regions(self.env, fixture)
        if not regs:
            return None, None, None
        c = np.asarray(regs[0][0], float)
        fxname = getattr(fixture, "name", "")
        try:
            anchor = np.array(self.env.sim.data.get_body_xpos(fxname + "_main"), float)
        except Exception:
            anchor = np.asarray(getattr(fixture, "pos", [0.0, 0.0, 0.0]), float)
        v = (c - anchor)[:2]
        n = float(np.linalg.norm(v))
        if n < 0.05:
            return None, None, None
        pull = v / n
        m, d = self.env.sim.model, self.env.sim.data
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        from .scene_placement import geom_bounds
        for g in range(m.ngeom):
            gn = m.geom_id2name(g) or ""
            if fxname not in gn or not ("inner" in gn or "door" in gn):
                continue
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            bounds = geom_bounds(m, d, g)
            lo, hi = np.minimum(lo, bounds[0]), np.maximum(hi, bounds[1])
        if not bool(np.isfinite(lo).all()):
            return pull, None, c
        return pull, (lo, hi), c

    def _drawer_stand_xy(self, fixture, clearance=0.40):
        """Choose a base stance beyond the exposed drawer edge with the requested clearance."""
        if self.slide_open_frac(fixture) < 0.2:
            return None
        pull, aabb, c = self._slide_pull_dir(fixture)
        if pull is None:
            return None
        lat = np.array([-pull[1], pull[0]])
        _regs = live_regions(self.env, fixture)
        if _regs:
            _b = None
            for _cc, _hh, _RR in _regs:
                _p = float(np.dot(np.asarray(_cc, float)[:2], pull))
                if _b is None or _p > _b[0]:
                    _b = (_p, np.asarray(_hh, float), np.asarray(_RR, float))
            near = _b[0] + float(np.dot(np.abs(_b[1]),
                                        np.abs(_b[2].T @ np.append(pull, 0.0))))
        elif aabb is not None:
            lo, hi = aabb
            corners = np.array([[x, y] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])], float)
            near = float((corners @ pull).max())
        else:
            return None
        return pull * (near + float(clearance)) + lat * float(np.asarray(c[:2], float) @ lat)

    def _target_penetration(self, goal_xy):
        """Temporarily place the base at goal_xy and measure penetration and positioning error."""
        d = self.env.sim.data
        here = self.obj_pos("mobilebase0_base")[:2].copy()
        goal = np.asarray(goal_xy, float)
        qf0, qs0 = float(d.qpos[self.bf]), float(d.qpos[self.bs])
        dq = np.clip(np.linalg.lstsq(self._base_jac(), goal - here, rcond=None)[0], -5.0, 5.0)
        d.qpos[self.bf], d.qpos[self.bs] = qf0 + dq[0], qs0 + dq[1]
        self.env.sim.forward()
        pen = float(self.base_body_penetration())
        _tpg = ""
        try:
            _m, _dd = self.env.sim.model, self.env.sim.data
            _w = 0.0
            for _i in range(int(_dd.ncon)):
                _c = _dd.contact[_i]
                _g1, _g2 = int(_c.geom1), int(_c.geom2)
                _b1, _b2 = _g1 in self._base_geom_ids, _g2 in self._base_geom_ids
                if (_b1 ^ _b2) and float(_c.dist) < _w:
                    _w = float(_c.dist)
                    _tpg = (_m.geom_id2name(_g2 if _b1 else _g1) or "")
        except Exception:
            _tpg = "?"
        self._tp_geom = _tpg
        got = self.obj_pos("mobilebase0_base")[:2].copy()
        d.qpos[self.bf], d.qpos[self.bs] = qf0, qs0
        self.env.sim.forward()
        return pen, float(np.linalg.norm(got - goal))

    @motion_phase
    def nav_to_xy(self, goal_xy, grip=-1.0, facing=None):
        """Follow waypoints to a world XY goal and return arrival status and distance travelled."""
        goal_xy = np.asarray(goal_xy, dtype=float)
        import os
        if os.environ.get("PAMM_COLLISION_NAV", "0") == "1":
            from .collision_nav import navigate
            return navigate(self, goal_xy, grip, facing=facing)
        _ram0 = {}
        try:
            for _fni, _fxi in self.env.fixtures.items():
                _f0i = self.slide_open_frac(_fxi)
                if _f0i > 0.2:
                    _ram0[_fni] = _f0i
        except Exception:
            _ram0 = {}
        _pen, _terr = self._target_penetration(goal_xy)
        if _pen < -0.10 and _terr < 0.15:
            print("    [nav] 目标处真穿透 %.4f(落位误差 %.3f) 最深geom=%s ⇒ 仅记录, 不阻塞"
                  % (_pen, _terr, getattr(self, "_tp_geom", "?")), flush=True)
        _here = self.obj_pos("mobilebase0_base")[:2]
        waypoints = self._plan_path_astar(_here, goal_xy)
        if waypoints is None:
            # Retry in narrow passages with reduced grid inflation.
            waypoints = self._plan_path_astar(_here, goal_xy, inflate=0.0)
        if waypoints is not None and len(waypoints) > 1:
            _dl0 = float(np.linalg.norm(np.asarray(_here, float) - goal_xy))
            _pl0 = 0.0
            _pp0 = np.asarray(_here, float)
            for _w0 in waypoints:
                _wa0 = np.asarray(_w0, float)
                _pl0 += float(np.linalg.norm(_wa0 - _pp0))
                _pp0 = _wa0
            if _pl0 > 3.0 * max(_dl0, 0.3):
                print("    [nav] 绕路比 %.1f(路径 %.2fm / 直线 %.2fm) ⇒ 路径质量差"
                      % (_pl0 / max(_dl0, 0.3), _pl0, _dl0), flush=True)
        if waypoints is None:
            for _ck in (2, 3):
                waypoints = self._plan_path_astar(_here, goal_xy, clear_k=_ck)
                if waypoints is None:
                    continue
                _dl = float(np.linalg.norm(np.asarray(_here, float) - goal_xy))
                _pl = 0.0
                _pp = np.asarray(_here, float)
                for _w in waypoints:
                    _wa = np.asarray(_w, float)
                    _pl += float(np.linalg.norm(_wa - _pp))
                    _pp = _wa
                print("    [nav] 清±%d格后找到路径: %d 路点, 路径 %.2fm / 直线 %.2fm (比 %.2f)"
                      % (_ck, len(waypoints), _pl, _dl, _pl / max(_dl, 1e-6)), flush=True)
                break
        if waypoints is None:
            _far = float(np.linalg.norm(np.asarray(_here, float) - goal_xy))
            _rc = getattr(self, "_astar_reach", None)
            print("    [nav] A* 两种膨胀均无路径 ⇒ 直线路径 %.2fm"
                  " | 起点扩出 %s"
                  % (_far, "n/a" if _rc is None else "%d/%d 格" % _rc), flush=True)
            waypoints = [goal_xy]
        total_travel = 0.0
        _wp_fails = 0
        for wp in waypoints:
            _ok, travel = self.drive_base_to(wp, grip=grip)
            total_travel += travel
            if not _ok and travel < 0.05:
                _wp_fails += 1
                if _wp_fails >= 3:
                    print("    [nav] %d 连续路点未到位 ⇒ 放弃" % _wp_fails, flush=True)
                    break
            else:
                _wp_fails = 0
        resid = float(np.linalg.norm(self.obj_pos("mobilebase0_base")[:2] - goal_xy))
        if resid > 0.10:
            # Finish at the requested coordinates after following grid waypoints.
            _, tr2 = self.drive_base_to(goal_xy, grip=grip)
            total_travel += tr2
            resid = float(np.linalg.norm(self.obj_pos("mobilebase0_base")[:2] - goal_xy))
        if _ram0:
            try:
                for _fni, _f0i in _ram0.items():
                    _f1i = self.slide_open_frac(self.env.fixtures[_fni])
                    if _f1i < _f0i - 0.1:
                        print("    [nav] 导航撞回 %s: 开度 %.2f→%.2f"
                              % (_fni, _f0i, _f1i), flush=True)
            except Exception:
                pass
        return (resid < 0.15), total_travel

    def nav_to_fixture(self, fixture, *, grip=-1.0,
                       return_status=False):
        """Drive along an A* route to the fixture. Return travel distance, with arrival status when
        requested.
        """
        from robocasa.utils import env_utils as EU
        try:
            pose = EU.compute_robot_base_placement_pose(self.env, ref_fixture=fixture)
            goal_xy = np.array(pose[0][:2]) if isinstance(pose, (tuple, list)) else np.array(pose[:2])
        except Exception:
            goal_xy = None
        if goal_xy is not None:
            ok, travel = self.nav_to_xy(goal_xy, grip=grip, facing=np.asarray(fixture.pos)[:2])
            if ok:
                return (True, travel) if return_status else travel
        return (False, 0.0) if return_status else 0.0

    # Hinged door motion
    _DOOR_STAND_OFFSET = 0.25

    def _part_pos(self, name):
        """Return the world position of a named fixture part."""
        try:
            return np.array(self.env.sim.data.get_body_xpos(name))
        except Exception:
            m = self.env.sim.model
            return np.array(self.env.sim.data.geom_xpos[m.geom_name2id(name)])

    def _discover_doors(self, fixture):
        """Find door handles and their hinge joints on the fixture."""
        m = self.env.sim.model
        fxname = getattr(fixture, "name", "")
        specs = []
        for j in range(m.njnt):
            jn = m.joint_id2name(j) or ""
            if not (fxname and fxname in jn):
                continue
            if int(m.jnt_type[j]) != 3:            # mjJNT_HINGE=3; slide 门→open_drawer
                continue
            if not ("hinge" in jn.lower() or "door" in jn.lower()):
                continue
            adr = int(m.jnt_qposadr[j])
            rng = np.array(m.jnt_range[j])
            side = "left" if "left" in jn.lower() else ("right" if "right" in jn.lower() else "")
            prefix = jn.split("_joint")[0]          # e.g. ..._fridge_door
            handle = None
            for b in range(m.nbody):
                bn = m.body_id2name(b) or ""
                if fxname in bn and "handle" in bn.lower() and (not side or side in bn.lower()):
                    handle = bn
                    break
            if handle is None:
                gnames = [m.geom_id2name(g) or "" for g in range(m.ngeom)]
                cands = [g for g in gnames if "handle" in g.lower() and g.startswith(prefix)
                         and (not side or side in g.lower())]
                if not cands:
                    cands = [g for g in gnames if fxname in g and "handle" in g.lower()
                             and (not side or side in g.lower())]
                if cands:
                    mains = [g for g in cands if g.endswith("_main")] or cands
                    handle = mains[0]               # 优先 ..._handle_main(主把手横杆)
            if handle is not None:
                specs.append((handle, adr, rng))
        return specs

    def _hinge_pivot(self, handle_body, hinge_adr, probe=0.15):
        """Estimate the hinge pivot and handle radius from a temporary joint rotation."""
        d = self.env.sim.data
        h0 = self._part_pos(handle_body)[:2].copy()
        q0 = float(d.qpos[hinge_adr])
        d.qpos[hinge_adr] = q0 + probe
        self.env.sim.forward()
        h1 = self._part_pos(handle_body)[:2].copy()
        d.qpos[hinge_adr] = q0
        self.env.sim.forward()
        c, s = np.cos(probe), np.sin(probe)
        R = np.array([[c, -s], [s, c]])
        A = np.eye(2) - R
        rhs = h1 - R @ h0
        try:
            p = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            p = np.linalg.lstsq(A, rhs, rcond=None)[0]
        r = float(np.linalg.norm(h0 - p))
        return p, r, h0

    def open_door(self, fixture, torso_h=0.34, n_arc=8, target_frac=0.85):
        """Open a hinged door by moving its handle along the hinge arc."""
        specs = self._discover_doors(fixture)
        if not specs:
            return False
        for handle_body, hinge_adr, hinge_range in specs:
            open_val = hinge_range[1] if abs(hinge_range[1]) >= abs(hinge_range[0]) else hinge_range[0]
            p, r, _ = self._hinge_pivot(handle_body, hinge_adr,
                                        probe=0.15 * (1.0 if open_val >= 0 else -1.0))
            h0 = self._part_pos(handle_body)
            z_h = float(h0[2])
            v0 = h0[:2] - p
            ang0 = float(np.arctan2(v0[1], v0[0]))
            d_total = float(open_val) * target_frac
            # Approach from outside the door's sweep.
            stand = np.asarray(p, float) + (r + self._DOOR_STAND_OFFSET) * np.array(
                [np.cos(ang0), np.sin(ang0)])
            self.nav_to_xy(stand)
            self.hard_set_torso(0.0 if z_h < 1.25 else torso_h)
            self.approach_clean(h0[:2])
            self.reach(np.array([h0[0], h0[1], z_h]), grip=-1.0, max_steps=140, tol=0.03)
            self.close_gripper(30)                         # 抓住把手
            for k in range(1, n_arc + 1):                  # 沿圆弧分段拉门(合爪拖门)
                ang = ang0 + d_total * k / n_arc
                tgt = np.array([p[0] + r * np.cos(ang), p[1] + r * np.sin(ang), z_h])
                self.reach(tgt, grip=1.0, max_steps=70, tol=0.05)
            self.open_gripper(15)                          # 松手
            self.reach(np.array([h0[0] - 0.20, h0[1], z_h]), grip=-1.0, max_steps=70, tol=0.06)  # 退出
        return True

    def open_drawer(self, fixture, target_frac=0.9, n_seg=6, standoff=0.5):
        """Open the drawer along its slide axis from the handle standoff."""
        m = self.env.sim.model
        d = self.env.sim.data
        fxname = getattr(fixture, "name", "")
        slide_adr, slide_rng = None, None
        for j in range(m.njnt):
            jn = m.joint_id2name(j) or ""
            if fxname and fxname in jn and ("slide" in jn.lower() or "drawer" in jn.lower()):
                slide_adr = int(m.jnt_qposadr[j]); slide_rng = np.array(m.jnt_range[j]); break
        if slide_adr is None:
            return False
        openv = slide_rng[0] if abs(slide_rng[0]) >= abs(slide_rng[1]) else slide_rng[1]
        if abs(float(d.qpos[slide_adr])) > abs(openv) * 0.30:
            return True
        handle = None
        for b in range(m.nbody):
            bn = m.body_id2name(b) or ""
            if fxname and fxname in bn and "handle" in bn.lower():
                handle = bn; break
        if handle is None:
            return False
        self.nav_to_fixture(fixture)
        self.hard_set_torso(0.0)                       # 抽屉把手低, torso 落底
        h0 = self.obj_pos(handle).copy()
        openv = slide_rng[0] if abs(slide_rng[0]) >= abs(slide_rng[1]) else slide_rng[1]
        q0 = float(d.qpos[slide_adr])
        d.qpos[slide_adr] = openv; self.env.sim.forward()
        h1 = self.obj_pos(handle).copy()
        d.qpos[slide_adr] = q0; self.env.sim.forward()
        pull = h1 - h0; pull[2] = 0.0
        n = float(np.linalg.norm(pull))
        if n < 1e-6:
            return False
        pull = pull / n
        dist = abs(float(openv)) * target_frac
        z_h = float(h0[2])
        bxy = self.obj_pos("mobilebase0_base")[:2]
        away = bxy - h0[:2]
        an = float(np.linalg.norm(away))
        away = away / an if an > 1e-6 else np.array([-1.0, 0.0])
        stand_goal = h0[:2] + away * standoff
        self.nav_to_xy(stand_goal)
        self.face_target(h0[:2])
        self.reset_arm()
        self.hard_set_torso(0.0)
        # Lower the hand to handle height before reaching under the countertop.
        eef = self.eef()
        self.reach(np.array([eef[0], eef[1], z_h]), grip=-1.0, max_steps=100, tol=0.03)
        self.reach(np.array([h0[0], h0[1], z_h]), grip=-1.0, max_steps=140, tol=0.03)
        self.close_gripper(30)                         # 抓把手
        for k in range(1, n_seg + 1):
            p = h0 + pull * (dist * k / n_seg)
            self.reach(np.array([p[0], p[1], z_h]), grip=1.0, max_steps=70, tol=0.05)
        self.open_gripper(15)                          # 松手
        back = h0 + pull * dist - pull * 0.15
        self.reach(np.array([back[0], back[1], z_h + 0.05]), grip=-1.0, max_steps=70, tol=0.06)
        return self.slide_open_frac(fixture) >= 0.30

    def _slide_joint(self, fixture):
        """返回该 fixture 的滑轨关节 (qpos地址, range) 或 (None, None)。"""
        m = self.env.sim.model
        fxname = getattr(fixture, "name", "")
        for j in range(m.njnt):
            jn = m.joint_id2name(j) or ""
            if fxname and fxname in jn and int(m.jnt_type[j]) == 2:
                return int(m.jnt_qposadr[j]), np.array(m.jnt_range[j])
        return None, None

    def slide_open_frac(self, fixture):
        """滑轨(抽屉)当前开度占量程的比例(0=关, 1=全开); 无滑轨关节返回 0。"""
        adr, rng = self._slide_joint(fixture)
        if adr is None:
            return 0.0
        ov = rng[0] if abs(rng[0]) >= abs(rng[1]) else rng[1]
        if abs(float(ov)) < 1e-6:
            return 0.0
        return float(abs(float(self.env.sim.data.qpos[adr]) / float(ov)))

    def close_drawer(self, fixture, standoff=0.55, n_seg=6, done_frac=0.15):
        """Push an open drawer toward its closed position in segments."""
        d = self.env.sim.data
        m = self.env.sim.model
        adr, rng = self._slide_joint(fixture)
        if adr is None:
            return False
        ov = rng[0] if abs(rng[0]) >= abs(rng[1]) else rng[1]
        q0 = float(d.qpos[adr])
        if abs(q0) < abs(float(ov)) * 0.1:
            return True                                  # 已基本关好, 零步返回
        fxname = getattr(fixture, "name", "")
        handle = None
        for b in range(m.nbody):
            bn = m.body_id2name(b) or ""
            if fxname and fxname in bn and "handle" in bn.lower():
                handle = bn
                break
        if handle is None:
            return False
        h0 = self.obj_pos(handle).copy()
        d.qpos[adr] = q0 * 0.5
        self.env.sim.forward()
        h1 = self.obj_pos(handle).copy()
        d.qpos[adr] = q0
        self.env.sim.forward()
        cdir = h1 - h0
        cdir[2] = 0.0
        n = float(np.linalg.norm(cdir))
        if n < 1e-6:
            return False
        cdir = cdir / n
        z_h = float(h0[2])
        _ok_nav, _ = self.nav_to_xy(h0[:2] - cdir[:2] * standoff)   # 站到把手正前方(开放侧)
        _d_hand = float(np.linalg.norm(self.obj_pos("mobilebase0_base")[:2] - h0[:2]))
        if (not _ok_nav) or _d_hand > 0.85:
            print("    [close] 底盘未到位(ok=%s 距把手 %.2fm) ⇒ 放弃推抽屉"
                  % (_ok_nav, _d_hand), flush=True)
            return False
        # Withdraw the arm from the drawer before pushing the front panel.
        _e0c = self.eef()
        self.reach(np.array([float(_e0c[0]), float(_e0c[1]), z_h + 0.25]),
                   grip=-1.0, max_steps=60, tol=0.03)
        self.reset_arm()
        self.face_target(h0[:2])
        self.reset_arm()
        self.set_torso(0.0)
        eef = self.eef()
        self.reach(np.array([eef[0], eef[1], z_h]), grip=-1.0, max_steps=100, tol=0.03)
        pre = h0[:2] - cdir[:2] * 0.10                   # 把手前 10cm
        self.reach(np.array([pre[0], pre[1], z_h]), grip=-1.0, max_steps=120, tol=0.04)
        self.close_gripper(20)                           # 收指: 侧面顶把手/面板
        _follow_ok = True
        push = abs(q0)
        for k in range(1, n_seg + 1):
            p = h0 + cdir * (push * k / n_seg)
            _dp = float(np.linalg.norm(np.asarray(p[:2], float)
                                       - self.obj_pos("mobilebase0_base")[:2]))
            if _dp > 0.60 and _follow_ok:
                # Release panel contact before repositioning the base.
                _q_bf = float(d.qpos[adr])
                self.drive_base_to(self.obj_pos("mobilebase0_base")[:2]
                                   + cdir[:2] * min(0.20, _dp - 0.50),
                                   tol=0.05, max_steps=80, face=False, grip=-1.0)
                _q_af = float(d.qpos[adr])
                if abs(_q_af) > abs(_q_bf) + 0.01:
                    _follow_ok = False
                    print("    [close] 底盘跟进反使开度 %.3f→%.3f ⇒ 停用后续跟进"
                          % (abs(_q_bf), abs(_q_af)), flush=True)
                self.close_gripper(10)
            self.reach(np.array([p[0], p[1], z_h]), grip=1.0, max_steps=90, tol=0.05)
        q_now = float(d.qpos[adr])
        if abs(q_now) >= abs(float(ov)) * done_frac:
            # 手臂未推到底 ⇒ 底盘向前推进 0.15m 协同补推
            bxy = self.obj_pos("mobilebase0_base")[:2]
            self.drive_base_to(bxy + cdir[:2] * 0.15, tol=0.03, max_steps=60, grip=1.0)
            h_cur = self.obj_pos(handle).copy()
            self.reach(np.array([h_cur[0] + cdir[0] * abs(q_now), h_cur[1] + cdir[1] * abs(q_now), z_h]),
                       grip=1.0, max_steps=80, tol=0.04)
        _q_end = float(d.qpos[adr])
        if abs(_q_end) > abs(q0) + 0.02:
            print("    [close] 推完开度反而增大 %.3f→%.3f(接触面/方向异常)"
                  % (abs(q0), abs(_q_end)), flush=True)
        self.open_gripper(10)
        hb = self.obj_pos(handle).copy()
        self.reach(np.array([hb[0] - cdir[0] * 0.25, hb[1] - cdir[1] * 0.25, z_h + 0.05]),
                   grip=-1.0, max_steps=70, tol=0.06)    # 退出
        return abs(float(d.qpos[adr])) < abs(float(ov)) * done_frac

    def open_fixture(self, fixture):
        """按 fixture 类型分派开合: 有 hinge 门(+把手)→open_door; 有 slide 抽屉→open_drawer;
        都无(sink 开放/无需开)→返回 False 跳过。空手调用(开门/抽屉需双手空)。"""
        _dd = self._discover_doors(fixture)
        _sa, _ = self._slide_joint(fixture)
        print("    [open_fixture] %s 铰链门%d 滑轨%s ⇒ %s"
              % (getattr(fixture, "name", "?")[-30:], len(_dd),
                 "有" if _sa is not None else "无",
                 "open_door(会抬躯干)" if _dd else
                 ("open_drawer" if _sa is not None else "跳过")), flush=True)
        if _dd:
            return self.open_door(fixture)
        m = self.env.sim.model
        fxname = getattr(fixture, "name", "")
        for j in range(m.njnt):
            jn = m.joint_id2name(j) or ""
            if fxname and fxname in jn and ("slide" in jn.lower() or "drawer" in jn.lower()):
                return self.open_drawer(fixture)
        return False

    def _contact_report(self, max_pairs=6, name_chars=32, lim_rad=0.09):
        """Summarize current robot contacts and joints close to their travel limits."""
        try:
            m, d = self.env.sim.model, self.env.sim.data
            ct, pad = [], 0
            for i in range(int(d.ncon)):
                c = d.contact[i]
                n1 = m.geom_id2name(c.geom1) or ""
                n2 = m.geom_id2name(c.geom2) or ""
                both = n1 + "|" + n2
                if "robot0" not in both and "gripper0" not in both:
                    continue
                if "_pad_" in n1 and "_pad_" in n2:
                    pad += 1                     # 两指垫互触 ⇒ 中间是空的
                    continue
                ct.append((float(c.dist), n1[-name_chars:], n2[-name_chars:]))
            ct.sort(key=lambda x: x[0])          # 最深(最负)在前
            lim = []
            for jn in self.env.robots[0].robot_joints:
                jid = int(m.joint_name2id(jn))
                q = float(d.qpos[int(m.jnt_qposadr[jid])])
                lo, hi = [float(x) for x in m.jnt_range[jid]]
                mg = min(q - lo, hi - q)
                if mg < float(lim_rad):
                    lim.append("%s余%.3f" % (jn[-7:], mg))
            return (" | 指垫互触%d | 接触%d 最深%s | 到限%s"
                    % (pad, len(ct),
                       ["%s~%s:%.4f" % (a, b, dd) for dd, a, b in ct[:max_pairs]],
                       lim or "无"))
        except Exception as ex:
            return " | 归因采集失败 %s" % repr(ex)[:40]

    # ---- 复合: 抓起一个物体(可选先导航到源 fixture) ----
    @motion_phase
    def pick(self, obj_body, src_fixture=None, retries=3, grasp_dz=-0.02, grasp_frac=None):
        """Grasp and lift the object. Return success and the object's vertical displacement."""
        self.last_pick_result = dict(body=obj_body, phase='navigation', grasp_attempted=False,
                                     reason='pick_navigation_failed')
        collision_nav = os.environ.get('PAMM_COLLISION_NAV', '0') == '1'
        from .admitted_pose import valid_entry
        validated = getattr(self, "spawn_stands", {}).get(obj_body)
        if collision_nav:
            from .pick_approach import approach
            if not approach(self, obj_body):
                return False, 0.0
        elif valid_entry(self, obj_body, validated):
            reached, _ = self.nav_to_xy(np.asarray(validated["stand"]), grip=-1.0,
                                       facing=self.obj_pos(obj_body)[:2])
            if not reached:
                print("    [pick] verified spawn stand could not be reached", flush=True)
                return False, 0.0
        _keep = 0.66
        if src_fixture is not None and not collision_nav:
            _obj_pre = self.obj_pos(obj_body)
            _d_pre = float(np.linalg.norm(self.obj_pos("mobilebase0_base")[:2] - _obj_pre[:2]))
            if _keep > 0.0 and _d_pre <= _keep:
                print("    [pick] 起点距物 %.2fm 已在成功带内(<=%.2f)"
                      " ⇒ 不做站位调整, 交给逼近爬行" % (_d_pre, _keep), flush=True)
            elif _d_pre > 0.60:
                _alt_pre = self._free_stand_near(_obj_pre[:2])
                if _alt_pre is not None:
                    _ok_r0, _tv_r0 = self.nav_to_xy(_alt_pre)
                    if not _ok_r0:
                        print("    [pick] 取件前补救导航失败: alt=%s 未到达"
                              % np.round(np.asarray(_alt_pre, float), 2), flush=True)
                else:
                    print("    [pick] Using fixture reference stand", flush=True)
                    self.nav_to_fixture(src_fixture)
            else:
                self.nav_to_fixture(src_fixture)
        # An explicit grasp fraction takes precedence over the body-specific calibration.
        if grasp_frac is None:
            grasp_frac = self.grasp_frac.get(obj_body)
        if grasp_frac is not None:
            grasp_dz = self.grasp_dz_from_frac(obj_body, grasp_frac)
        # Source counters use a lowered torso. Preserve physical continuity:
        # hard_set_torso created a measured 5.9 um unrecorded jump at pickup.
        self.set_torso(0.0)
        op0 = self.obj_pos(obj_body)
        d0 = float(np.linalg.norm(self.obj_pos("mobilebase0_base")[:2] - op0[:2]))
        if d0 > max(0.6, _keep) and not collision_nav:
            alt = self._free_stand_near(op0[:2])
            if alt is not None:
                _ok_r, _tv_r = self.nav_to_xy(alt)
                if not _ok_r:
                    print("    [pick] 补救导航失败: alt=%s 未到达 ⇒ A*无路或drive受阻"
                          % np.round(np.asarray(alt, float), 2), flush=True)
            d1 = float(np.linalg.norm(self.obj_pos("mobilebase0_base")[:2] - op0[:2]))
            if d1 > 0.6:
                print("    [pick] 站位补救不足 %.2fm→%.2fm alt=%s"
                      % (d0, d1, "None" if alt is None else np.round(alt, 2)), flush=True)
                if d1 > 0.85:
                    self._hold_yaw = None
                    return False, 0.0
        _dnow = float(np.linalg.norm(self.obj_pos("mobilebase0_base")[:2] - op0[:2]))
        _rx, _ry, _pen = self.approach_clean(op0[:2], max_adv=max(0.35, _dnow - 0.30), min_dist=0.40)
        _daft = float(np.linalg.norm(self.obj_pos("mobilebase0_base")[:2]
                                     - self.obj_pos(obj_body)[:2]))
        if _daft > 0.45:
            print("    [pick] 逼近后仍 %.2fm (rel=%.2f,%.2f pen=%.4f) ⇒ 检查站位与后续抓取结果"
                  % (_daft, _rx, _ry, _pen), flush=True)
            from .pick_approach import PICK_ABORT_DISTANCE
            if _daft > PICK_ABORT_DISTANCE:
                self.last_pick_result.update(reason='pick_approach_out_of_reach', phase='pregrasp',
                    grasp_attempted=False, navigation_succeeded=True if collision_nav else None,
                    object_distance=_daft, maximum=PICK_ABORT_DISTANCE,
                    base_xy=self.obj_pos('mobilebase0_base')[:2].tolist(),
                    object_xy=self.obj_pos(obj_body)[:2].tolist())
                self._hold_yaw = None
                return False, 0.0
        # Check the arm reset before descending to grasp.
        if getattr(self, "_last_reset_ok", None) is False:
            print("    [pick] reset remained unconverged ⇒ skip grasp", flush=True)
            self.last_pick_result.update(reason='pick_posture_unavailable', phase='pregrasp')
            self._hold_yaw = None
            return False, 0.0
        if self.grip_tilt_deg() > 75.0:
            _t0o, _r0o, _y0o = self.grip_ori_report()
            print("    [pick] 夹爪姿态异常 tilt=%.0f°(相对锚%.0f° 指连线yaw%.0f°)"
                  " ⇒ reset_arm 修正" % (_t0o, _r0o, _y0o), flush=True)
            _rok = self.reset_arm()
            _t1o, _r1o, _y1o = self.grip_ori_report()
            print("    [pick] reset_arm 返回%s ⇒ tilt %.0f°→%.0f° 相对锚 %.0f°→%.0f°"
                  " 指连线yaw %.0f°→%.0f°"
                  % (_rok, _t0o, _t1o, _r0o, _r1o, _y0o, _y1o), flush=True)
            if self.grip_tilt_deg() > 75.0:
                _e2o = self.eef()
                self.reach(np.array([float(_e2o[0]), float(_e2o[1]),
                                     float(_e2o[2]) + 0.20]),
                           grip=-1.0, max_steps=60, tol=0.03)
                _rok2 = self.reset_arm()
                _t2o, _r2o, _y2o = self.grip_ori_report()
                print("    [pick] 抬臂0.20m后重试复位 返回%s ⇒ tilt %.0f°→%.0f°"
                      " 相对锚 %.0f°→%.0f°"
                      % (_rok2, _t1o, _t2o, _r1o, _r2o), flush=True)
            if self.grip_tilt_deg() > 75.0:
                print("    [pick] 修正后仍 tilt=%.0f° ⇒ 放弃本次抓取(pick_fail)"
                      % self.grip_tilt_deg(), flush=True)
                self._hold_yaw = None
                return False, 0.0
        dz = 0.0
        self.last_pick_result.update(phase='grasp', grasp_attempted=True, reason='pick_fail')
        for attempt in range(retries):
            op = self.obj_pos(obj_body)
            # Raise the fingers above the object before rotating the wrist.
            self.reach(op + np.array([0, 0, 0.18]), grip=-1.0, max_steps=120, tol=0.02)
            # Align the finger closing direction to the object's short axis.
            yaw = self.obj_short_axis_yaw(obj_body)
            if yaw is not None:
                self.align_yaw(yaw, hold_pos=self.eef())
            _tl, _rl, _yl = self.grip_ori_report()
            if _tl > 75.0:
                print("    [pick] 循环内姿态异常(第%d次): tilt=%.0f° 相对锚%.0f°"
                      " 指连线yaw=%.0f° ⇒ 抬臂脱离后复位"
                      % (attempt + 1, _tl, _rl, _yl), flush=True)
                _epl = self.eef()
                self.reach(np.array([float(_epl[0]), float(_epl[1]),
                                     float(_epl[2]) + 0.20]),
                           grip=-1.0, max_steps=60, tol=0.03)
                _okl = self.reset_arm()
                _tl2, _rl2, _yl2 = self.grip_ori_report()
                print("    [pick] 循环内复位 返回%s ⇒ tilt %.0f°→%.0f°"
                      " 相对锚 %.0f°→%.0f°"
                      % (_okl, _tl, _tl2, _rl, _rl2), flush=True)
                # Reacquire the object position and finger alignment after resetting the arm.
                self.reach(self.obj_pos(obj_body) + np.array([0, 0, 0.18]),
                           grip=-1.0, max_steps=120, tol=0.02)
                _yw2 = self.obj_short_axis_yaw(obj_body)
                if _yw2 is not None:
                    self.align_yaw(_yw2, hold_pos=self.eef())
            op = self.obj_pos(obj_body)
            if self._is_toppled(obj_body):
                lo_abs, hi_abs = self._obj_z_abs(obj_body)
                descend_target = np.array([op[0], op[1], 0.5 * (lo_abs + hi_abs)])
            else:
                descend_target = op + np.array([0, 0, float(grasp_dz)])
            _why, _res = self._descend_saturating(descend_target, obj_body)
            _e, _o = self.eef(), self.obj_pos(obj_body)
            _dh = float(np.linalg.norm((_e - _o)[:2]))
            _dv = float(_e[2] - _o[2])
            _ye = (None if yaw is None
                   else float(((yaw - self._grip_yaw() + 90) % 180) - 90))
            # Capture contact geometry before closing the fingers or lifting.
            _rep = self._contact_report()
            self.close_gripper(35)
            self.lift(op)
            dz = self.obj_pos(obj_body)[2] - op0[2]
            if dz <= 0.03:
                print("    [pick] 第%d次抓空: descend=%s 残差%.3f | 合爪前 水平偏%.3f 竖直%.3f"
                      " | yaw残差%s | dz=%.3f%s"
                      % (attempt + 1, _why, _res, _dh, _dv,
                         "n/a" if _ye is None else "%.1f度" % _ye, dz, _rep), flush=True)
                try:
                    _sd = self.env.sim.data
                    _zl = float(_sd.get_body_xpos("gripper0_right_leftfinger")[2])
                    _zr = float(_sd.get_body_xpos("gripper0_right_rightfinger")[2])
                    _ztop = float(self.obj_pos(obj_body)[2]) + float(self._obj_half_z(obj_body))
                    print("      [pick-指尖] 左%.3f 右%.3f 高差%.3f | 物顶%.3f"
                          " | 低指尖-物顶%+.3f | tilt%.1f度"
                          % (_zl, _zr, abs(_zl - _zr), _ztop,
                             min(_zl, _zr) - _ztop, self.grip_tilt_deg()), flush=True)
                except Exception as _fe:
                    print("      [pick-指尖] 取值失败 %r" % (_fe,), flush=True)
            from pamm.release_verify import gripper_contacts
            grasp_contacts = gripper_contacts(self, obj_body)
            if dz > 0.03 and not grasp_contacts:
                print("    [pick] lifted without target contact; retry without attachment", flush=True)
            if dz > 0.03 and grasp_contacts > 0:
                self._hold_yaw = None           # 抓取成功: 释放 yaw 保持(place 阶段用默认下压姿态)
                self._capture_grasp(obj_body)
                from .carry_clearance import verified_tuck
                verified_tuck(self, obj_body)
                self._n_successful_takes = getattr(self, "_n_successful_takes", 0) + 1
                self.last_pick_result.update(phase='picked', reason=None, lift=float(dz))
                return True, float(dz)
            self.open_gripper(15)               # 抓空 → 张爪重新对中再试
            self.reach(op + np.array([0, 0, 0.12]), grip=-1.0, max_steps=80, tol=0.03)
        self._hold_yaw = None                   # 失败也复位, 不污染后续原语
        return False, float(dz)

    def _obj_half_z(self, obj_body):
        """Return the vertical half-extent of the object geometry in metres."""
        m, d = self.env.sim.model, self.env.sim.data
        name = obj_body[:-5] if obj_body.endswith("_main") else obj_body
        lo, hi = 1e9, -1e9
        for g in range(m.ngeom):
            bn = m.body_id2name(m.geom_bodyid[g]) or ""
            if not bn.startswith(name):
                continue
            gz = float(d.geom_xpos[g][2])
            s = np.array(m.geom_size[g], float)
            if int(m.geom_type[g]) == 6:
                R = np.array(d.geom_xmat[g], float).reshape(3, 3)
                hz = float((np.abs(R) @ s)[2])
            else:
                hz = float(np.max(s))
            lo, hi = min(lo, gz - hz), max(hi, gz + hz)
        return float((hi - lo) * 0.5) if hi > lo else 0.06

    def _obj_z_range(self, obj_body, collision_only=True):
        """Return the object's lowest and highest geometry coordinates relative to its body origin."""
        m, d = self.env.sim.model, self.env.sim.data
        name = obj_body[:-5] if obj_body.endswith("_main") else obj_body
        oz = float(self.obj_pos(obj_body)[2])
        ids = [g for g in range(m.ngeom)
               if (m.body_id2name(m.geom_bodyid[g]) or "").startswith(name)]
        if collision_only:
            ids = [g for g in ids if int(m.geom_contype[g]) != 0] or ids
        lo, hi = 1e9, -1e9
        for g in ids:
            gz = float(d.geom_xpos[g][2])
            R = np.array(d.geom_xmat[g], float).reshape(3, 3)
            hz = float((np.abs(R) @ np.array(m.geom_size[g], float))[2])
            lo, hi = min(lo, gz - hz), max(hi, gz + hz)
        if hi <= lo:
            return -0.06, 0.06
        return lo - oz, hi - oz

    def grasp_dz_from_frac(self, obj_body, frac):
        """Convert the grasp height fraction to a vertical offset from the body origin."""
        lo, hi = self._obj_z_range(obj_body)
        return float(lo + float(np.clip(frac, 0.0, 1.0)) * (hi - lo))

    def _place_clearance_z(self, fixture, obj_body, target_z, margin=0.10):
        """Compute a transit height that clears the container rim with the held object."""
        tops = []
        if fixture is not None:
            for c, h, _R in live_regions(self.env, fixture):
                tops.append(float(c[2] + h[2]))
        base = float(target_z) + 0.12
        if not tops:
            return base
        return max(base, max(tops) + self._obj_half_z(obj_body) + float(margin))

    @motion_phase
    def place(self, obj_body, home_xy_z, home_fixture=None, hold_guard=None,
              retarget=None, release_guard=None, extra_withdrawal=True,
              stop_release_when_supported=False):
        """Carry and release the object at the current target."""
        home_xy_z = np.asarray(home_xy_z, dtype=float)
        self.last_release = {"body": obj_body, "released": None}
        restaged = False

        # Refresh the placement point as the drawer moves.
        def _retarget_now(_tag):
            nonlocal home_xy_z
            if retarget is None:
                return True
            _nt = retarget()
            if _nt is None:
                print("    [place] 重算落点(%s): 当前开度 %.0f%% 的暴露开口容不下"
                      " ⇒ target_invalid"
                      % (_tag, 100.0 * self.slide_open_frac(home_fixture)), flush=True)
                return False
            _dm = float(np.linalg.norm(np.asarray(_nt, float)[:2] - home_xy_z[:2]))
            if _dm > 0.01:
                print("    [place] 重算落点(%s): 移动 %.3fm (开度 %.0f%%)"
                      % (_tag, _dm, 100.0 * self.slide_open_frac(home_fixture)),
                      flush=True)
            home_xy_z = np.asarray(_nt, float)
            return True
        if home_fixture is None and not _retarget_now("放置开始"):
            return "target_invalid"
        if home_xy_z[2] > 1.35 and home_fixture is not None:
            return self._place_high(obj_body, home_xy_z, home_fixture,
                                    hold_guard=hold_guard)
        stand_fixed = False
        if home_fixture is not None:
            stand = self._drawer_stand_xy(home_fixture)
            if stand is not None:
                _navigation_start = self.obj_pos("mobilebase0_base")[:2].copy()
                self.retreat_from_fixture()
                if os.environ.get('PAMM_COLLISION_NAV', '0') == '1':
                    from .navigation_cost import choose_destination_stand
                    stand = choose_destination_stand(self, home_xy_z, home_fixture)
                    if stand is None:
                        return 'unreachable'
                _nav_ok, _ = self.nav_to_xy(stand, grip=1.0, facing=home_xy_z[:2])
                if float(np.linalg.norm(
                        self.obj_pos("mobilebase0_base")[:2]
                        - np.asarray(stand, float))) > 0.30:
                    _alt = self._free_stand_near(home_xy_z[:2])
                    if _alt is not None:
                        print("    [place] 托盘外站位到不了 ⇒ 换真穿透验证过的候选 %s"
                              % np.round(np.asarray(_alt, float), 2), flush=True)
                        _nav_ok, _ = self.nav_to_xy(np.asarray(_alt, float), grip=1.0, facing=home_xy_z[:2])
                if not _nav_ok:
                    print("    [place] navigation failed; skip arm placement", flush=True)
                    return "unreachable"
                if (np.linalg.norm(self.obj_pos("mobilebase0_base")[:2] - _navigation_start) < .03
                        and np.linalg.norm(self.obj_pos("mobilebase0_base")[:2] - home_xy_z[:2]) > .72):
                    print("    [place] 两个站位均未产生有效移动 ⇒ 停止重复同一路线", flush=True)
                    return "unreachable"
                if not _retarget_now("导航后"):
                    return "target_invalid"
                for _try_s in range(2):
                    _d_bt = float(np.linalg.norm(self.obj_pos("mobilebase0_base")[:2]
                                                 - home_xy_z[:2]))
                    if _d_bt <= 0.72:
                        break
                    print("    [place] 站位后仍距落点 %.2fm(>0.72) ⇒ 第%d次重试站位"
                          % (_d_bt, _try_s + 1), flush=True)
                    _nav_ok, _ = self.nav_to_xy(np.asarray(stand, float), grip=1.0, facing=home_xy_z[:2])
                    if float(np.linalg.norm(self.obj_pos("mobilebase0_base")[:2]
                                            - home_xy_z[:2])) > 0.72:
                        _alt2 = self._free_stand_near(home_xy_z[:2])
                        if _alt2 is not None:
                            _nav_ok, _ = self.nav_to_xy(np.asarray(_alt2, float), grip=1.0, facing=home_xy_z[:2])
                    if not _nav_ok:
                        print("    [place] stand retry failed; skip arm placement", flush=True)
                        return "unreachable"
                self.face_target(home_xy_z[:2], grip=1.0)   # 朝落点(手臂 OSC 在 base 系, 朝向影响可达)
                # Recompute the live opening before lowering the gripper.
                if not _retarget_now("下探前"):
                    return "target_invalid"
                stand_fixed = True
            elif os.environ.get('PAMM_COLLISION_NAV', '0') == '1':
                # Use the admission rules to select a stand at the sink.
                from .navigation_cost import choose_destination_stand
                self.retreat_from_fixture()
                stand = choose_destination_stand(self, home_xy_z, home_fixture)
                if stand is None:
                    return 'unreachable'
                reached, _ = self.nav_to_xy(stand, grip=1.0, facing=home_xy_z[:2])
                if not reached:
                    return 'unreachable'
                if not _retarget_now('导航后'):
                    return 'target_invalid'
                stand_fixed = True
            else:
                self.retreat_from_fixture()
                _nav_ok, _ = self.nav_to_fixture(home_fixture, grip=1.0, return_status=True)
                if float(np.linalg.norm(self.obj_pos("mobilebase0_base")[:2] - home_xy_z[:2])) > 0.9:
                    alt = self._free_stand_near(home_xy_z[:2])
                    if alt is not None:
                        _nav_ok, _ = self.nav_to_xy(alt, grip=1.0, facing=home_xy_z[:2])
                        restaged = True
                if not _nav_ok:
                    print("    [place] fixture navigation failed; skip arm placement", flush=True)
                    return "unreachable"
        _open_slide = (home_fixture is not None and self.slide_open_frac(home_fixture) > 0.2)
        if not stand_fixed:
            self.approach_clean(home_xy_z[:2], hold=True,
                               max_adv=0.0 if (restaged or _open_slide) else 0.35)
        if home_fixture is None and not _retarget_now("释放准备"):
            return "target_invalid"
        if (home_fixture is None
                and float(np.linalg.norm(self.obj_pos("mobilebase0_base")[:2]
                                         - home_xy_z[:2])) > 0.68):
            return "unreachable"
        if hold_guard is not None and not hold_guard():
            return "dropped"
        self.close_gripper(10)                             # 重新夹紧
        # Raise the carried object above the rim before moving horizontally.
        clear_z = (self._place_clearance_z(home_fixture, obj_body, float(home_xy_z[2]))
                   if _open_slide else float(home_xy_z[2]) + 0.12)
        above = np.array([home_xy_z[0], home_xy_z[1], clear_z])
        n_try = 3 if home_fixture is not None else 1
        for attempt in range(n_try):
            e0 = self.eef()
            travel_z = max(float(e0[2]), float(clear_z))
            _rz_last, _rz_stall = float(self.eef()[2]), 0
            for _rt in range(120):
                if self._step(np.array([e0[0], e0[1], travel_z]), 1.0) < 0.03:
                    break
                _zn = float(self.eef()[2])
                if abs(_zn - _rz_last) < 0.0015:
                    _rz_stall += 1
                    if _rz_stall >= 20:
                        print("    [place] 升段竖直饱和于 z=%.3f(目标 %.3f) ⇒ 停止硬压"
                              "(疑被上方结构挡住)%s"
                              % (_zn, travel_z, self._contact_report()), flush=True)
                        break
                else:
                    _rz_stall = 0
                _rz_last = _zn
            self.reach(np.array([home_xy_z[0], home_xy_z[1], travel_z]),
                       grip=1.0, max_steps=120, tol=0.02)                                     # ②高处水平移
            # 下探释放点: 逐次更低(贴近盒底不弹出), 释放前把物体贴到 eef 正下确保对准
            drop_z = home_xy_z[2] - 0.02 - 0.03 * attempt
            # Use the grip-to-object offset to keep the object's bottom above the support at release.
            _sup = None
            if home_fixture is not None:
                for _c, _h, _Rr in live_regions(self.env, home_fixture):
                    _loc = np.asarray(_Rr, float).T @ (home_xy_z - np.asarray(_c, float))
                    if (abs(float(_loc[0])) <= float(_h[0]) + 0.02
                            and abs(float(_loc[1])) <= float(_h[1]) + 0.02):
                        _b = float(_c[2]) - float(_h[2])
                        _sup = _b if _sup is None else max(_sup, _b)
            if _sup is not None:
                _hang = float(np.clip(float(self._sticky_down), 0.0, 0.25))
                _hh = float(self._obj_half_z(obj_body))
                try:
                    _lo_rel = float(self._obj_z_range(obj_body)[0])
                    if _lo_rel < 0.0:
                        _hh = -_lo_rel
                except Exception:
                    pass
                _need = _sup + 0.005 + _hang + _hh
                if _need > drop_z + 0.03 + 1e-6:
                    print("    [place] 穿板守卫: 原释放高 %.3f 会把物体底面按到支撑面 %.3f"
                          " 之下(悬挂 %.3f 半高 %.3f) ⇒ 抬到 %.3f"
                          % (drop_z + 0.03, _sup, _hang, _hh, _need), flush=True)
                    drop_z = _need - 0.03
            self.reach(np.array([home_xy_z[0], home_xy_z[1], drop_z + 0.03]),
                       grip=1.0, max_steps=120, tol=0.012)
            _herr = float(np.linalg.norm((self.eef() - home_xy_z)[:2]))
            if _herr > 0.15:
                print("    [place] 释放点水平偏差 %.2fm(>0.15) ⇒ 放弃释放(防容器外坠物)"
                      % _herr, flush=True)
                return "unreachable"
            if hold_guard is not None and not hold_guard():
                return "dropped"
            # Every release, including one geometrically inside the home, must
            # finish its withdrawal before the next action may assume an empty hand.
            if release_guard is not None and not release_guard():
                print("    [place] actual release footprint is unsafe ⇒ keep holding", flush=True)
                return "target_invalid"
            from pamm.release_verify import release_and_verify
            released, detail = release_and_verify(self, obj_body,
                stop_when_supported=stop_release_when_supported)
            if released is not True:
                print("    [place] release not confirmed: %s" % detail, flush=True)
                return "held"
            break
        if not extra_withdrawal:
            return None
        self.reach(above + np.array([0, 0, 0.03]), grip=-1.0, max_steps=70, tol=0.03)
        # Recheck after the full retreat: a handle can catch the palm on the way out.
        from pamm.release_verify import gripper_contacts
        if gripper_contacts(self, obj_body) > 0:
            released, _ = release_and_verify(self, obj_body)
            if released is not True:
                return "held"
        return None

    def _place_high(self, obj_body, home_xy_z, home_fixture=None, torso_h=0.34,
                    hold_guard=None):
        """Place a carried object on a high shelf using the torso lift."""
        home_xy_z = np.asarray(home_xy_z, dtype=float)
        if home_fixture is not None:
            reached, _ = self.nav_to_fixture(home_fixture, grip=1.0, return_status=True)
            if not reached:
                return "unreachable"
        self.hard_set_torso(torso_h)
        self.approach_clean(home_xy_z[:2], hold=True)      # 持物逼近隔板前(穿柜守卫)
        self.close_gripper(10)                             # 夹紧
        above = np.array([home_xy_z[0], home_xy_z[1], home_xy_z[2] + 0.10])
        for attempt in range(3):
            self.reach(above, grip=1.0, max_steps=140, tol=0.02)
            drop_z = home_xy_z[2] - 0.01 - 0.02 * attempt  # 逐次更低探入盒内
            self.reach(np.array([home_xy_z[0], home_xy_z[1], drop_z]),
                       grip=1.0, max_steps=140, tol=0.015)
            if hold_guard is not None and not hold_guard():
                return "dropped"
            from pamm.release_verify import release_and_verify, gripper_contacts
            released, _ = release_and_verify(self, obj_body)
            if released is not True:
                return "held"
            break
        self.reach(above, grip=-1.0, max_steps=70, tol=0.04)  # 空手退出
        if gripper_contacts(self, obj_body) > 0:
            released, _ = release_and_verify(self, obj_body)
            if released is not True:
                return "held"
        return None
