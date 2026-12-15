"""Prepare RoboCasa episodes, execute collection plans and record control-step observations and
actions.
"""
import os, re, sys, json
os.environ["MUJOCO_GL"] = "egl"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pamm.runtime import ROOT
import numpy as np
import pamm.envs.preference_tidy as PT
from pamm.motion_primitives import (ArmController, container_place_target,
                                        inside_margins, exposed_place_target)
from pamm.expert_data import ExpertRecorder
from pamm.sim_evaluator import SimStateReader
from pamm.observation_view import CAM_BASE, CAM_WRIST
from pamm.preference_labels import canonical_record
from robocasa.utils.env_utils import create_env
import robocasa.utils.object_utils as OU
from robocasa.models.fixtures import FixtureType

IMG = (".png", ".jpg", ".jpeg")
_M = re.compile(r"Error opening file ['\"]?([^'\"]+?)['\"]?[):]")
# Resolve scripted collection output relative to the project root.
PAMM_ROOT = str(ROOT)
HOME_FT = {"sink": FixtureType.SINK, "drawer": FixtureType.DRAWER,
           "drawer2": FixtureType.DRAWER, "drawer3": FixtureType.DRAWER}
# Instance aliases distinguish multiple containers of the same type.
HOME_INST = {"drawer": 0, "drawer2": 1, "drawer3": 2}
# Use distinct instruction labels for multiple drawers in the same scene.
HOME_LANG = {"drawer": "top drawer", "drawer2": "second drawer",
             "drawer3": "third drawer", "sink": "sink"}
LANG_COARSE = "tidy the kitchen"


class CarryConflict(Exception):
    """Raised when an occupied gripper cannot be cleared for the next object."""


class StepCap(BaseException):
    """Cancel a rollout without being swallowed by primitive retry handlers.

    Entry points catch this explicitly and preserve partial recordings.
    """


def _frame_collision(env, pen_th=-0.002):
    """Return the arm/base collision flag and deepest signed penetration in millimetres."""
    m, d = env.sim.model, env.sim.data
    worst = 0.0
    for i in range(int(d.ncon)):
        c = d.contact[i]
        n1 = m.body_id2name(int(m.geom_bodyid[c.geom1])) or ""
        n2 = m.body_id2name(int(m.geom_bodyid[c.geom2])) or ""
        r1 = n1.startswith("robot0_link") or n1.startswith("mobilebase0")
        r2 = n2.startswith("robot0_link") or n2.startswith("mobilebase0")
        if r1 == r2:
            continue                       # 机器人×机器人 / 环境×环境 都不算
        _oth = n2 if r1 else n1
        if not _oth or "floor" in _oth or "ground" in _oth:
            continue                       # 世界体/地板的支撑接触是常态
        if float(c.dist) < pen_th:
            worst = min(worst, float(c.dist))
    return (worst < pen_th, int(round(worst * 1000)))


def _readable(name):
    """资产/容器名 → 自然语言片段(下划线换空格)。"""
    return (name or "object").replace("_", " ")


def _subtask_lang(kind, obj, home, group=None, asset=None):
    """Build a frame-level instruction from the operation, object and destination."""
    _a = asset or (PT.GROUP_TO_OBJGROUP.get(group, group) if group else obj)
    asset = _readable(_a)
    if kind == "stage":
        return "set the %s aside on the counter" % asset
    if kind == "recovery":
        return "safely set down the held %s on the counter" % asset
    if kind == "navigation_prepare":
        return "retract the empty arm for navigation"
    hn = HOME_LANG.get(home, _readable(home))
    if kind == "close_drawer":
        return "close the %s" % hn
    return "put the %s in the %s" % (asset, hn)


def _annotate_recovery_segment(segment, records):
    """Keep recovery outcomes on partial and normally completed trajectories."""
    if segment.get("kind") != "recovery":
        return
    record = next((r for r in records if r.get("i") == segment["i"]
                   and r.get("kind") == "recovery"), None)
    if record is not None:
        segment.update({key: record.get(key) for key in
                        ("plan_i", "reason", "released", "fail_mode", "skipped")})


def mk(p):
    """Report the missing kitchen texture and its installation command."""
    raise RuntimeError(
        "Missing kitchen texture: %s\n"
        "  python -m robocasa.scripts.download_kitchen_assets --type tex tex_generative" % p)


def inst(spec, seed, diagnostics=None):
    PT.PreferenceTidy.set_episode_spec(canonical_record(spec))
    for _ in range(2500):
        env = None
        try:
            try:
                from pamm.lw_containers import register as _reg_lw
                _reg_lw()
            except Exception:
                pass
            env = create_env(env_name="PreferenceTidy", robots="PandaOmron", seed=seed,
                             obj_registries=["lightwheel"])
            env.reset()
            return env
        except BaseException as ex:
            if diagnostics is not None:
                import traceback
                diagnostics.append(dict(type=type(ex).__name__, message=str(ex),
                                        detail=getattr(ex,'detail',None),
                                        traceback=traceback.format_exc()))
            if env is not None:
                env.close()
            if not isinstance(ex, Exception):
                raise
            m = _M.search(str(ex))
            if m and m.group(1).lower().endswith(IMG):
                mk(m.group(1)); continue
            return None
    return None


def _drawer_tops(env, z_min=0.60):
    """Return accessible top drawers sorted by fixture name."""
    out = [(nm, fx) for nm, fx in env.fixtures.items()
           if type(fx).__name__ == "Drawer"
           and float(np.asarray(getattr(fx, "pos", [0.0, 0.0, 0.0]), float)[2]) >= z_min]
    return sorted(out, key=lambda x: x[0])


def home_fx(env, hname):
    """Resolve a semantic home or numbered instance to a fixture in the scene."""
    if hname in MOVABLE_HOMES:
        return None
    if hname == 'drawer':
        fixture = getattr(env, 'drawer', None)
        if fixture is None or type(fixture).__name__ != 'Drawer':
            raise ValueError('Scene has no frozen target drawer')
        return fixture
    if hname not in HOME_INST:
        return env.get_fixture(HOME_FT[hname])
    first = home_fx(env, "drawer")
    tops = _drawer_tops(env)
    fnm = next((nm for nm, fx in tops if fx is first), "")
    fstk = re.sub(r"_\d+$", "", fnm)                     # stack 前缀 = 去掉末尾 _<层号>
    cand = [(0 if re.sub(r"_\d+$", "", nm) != fstk else 1, nm, fx)
            for nm, fx in tops if fx is not first]
    cand.sort(key=lambda t: (t[0], t[1]))
    idx = HOME_INST[hname] - 1
    return cand[idx][2] if len(cand) > idx else first


def preopen_drawers(env, fixtures, frac=0.9, ctrl=None):
    """Pre-open slide drawers during scene initialization."""
    m = env.sim.model
    opened = []
    from pamm.fixture_policy import latch_unused_dishwashers
    latched = latch_unused_dishwashers(env, fixtures)
    if latched:
        print("  [dishwasher-latch]", latched, flush=True)
    for _hn, fx in fixtures.items():
        if type(fx).__name__ != "Drawer" and not str(_hn).startswith("drawer"):
            continue
        fxname = getattr(fx, "name", "")
        if not fxname:
            continue
        for j in range(m.njnt):
            jn = m.joint_id2name(j) or ""
            if fxname in jn and int(m.jnt_type[j]) == 2:          # mjJNT_SLIDE
                adr = int(m.jnt_qposadr[j])
                rng = m.jnt_range[j]
                ov = rng[0] if abs(rng[0]) >= abs(rng[1]) else rng[1]
                env.sim.data.qpos[adr] = float(ov) * frac
                opened.append((jn, round(float(ov) * frac, 3)))
    if opened:
        env.sim.forward()
        if ctrl is not None:
            pen = float(ctrl.base_body_penetration(skip_inner=False))
            if pen < -0.01:
                mv, p0, p1 = ctrl.clear_initial_overlap()
                print("  [preopen] 初始重叠 pen=%.4f ⇒ 直写退让 %.2fm ⇒ pen=%.4f"
                      % (p0, mv, p1), flush=True)
    return opened


def load_grasp_fracs():
    """Load selected grasp height fractions by asset name."""
    out = {}
    for path, nested in ((os.path.join(PAMM_ROOT, "configs", "grasp_scan.json"), False),
                         (os.path.join(PAMM_ROOT, "configs", "grasp_annotations.json"), True)):
        if not os.path.exists(path):
            continue
        try:
            d = json.load(open(path))
            items = (d.get("assets") or {}) if nested else d
            for k, v in items.items():
                ch = (v or {}).get("chosen")
                if isinstance(ch, dict) and ch.get("frac_z") is not None and k not in out:
                    out[str(k)] = float(ch["frac_z"])
        except Exception as ex:
            print("  [grasp] 读 %s 失败(沿用默认抓取高度): %s"
                  % (os.path.basename(path), repr(ex)[:60]), flush=True)
    return out


DEFERRED_IMAGE = np.zeros((1, 1, 3), np.uint8)
IMG_WH = 224                           # RGB image width and height in pixels.


class _Recorder(ExpertRecorder):
    """Record synchronized camera images, robot state and privileged scene data at each control step."""

    from pamm.observation_view import GEOMETRY_SCHEMA as observation_geometry

    def _obs(self):
        env, ctrl = self.env, self.ctrl
        from pamm.observation_view import ObservationView
        if getattr(self,'_observation_view',None) is None:
            self._observation_view = ObservationView(env.sim)
            if callable(getattr(env,'close',None)):
                previous_close = env.close
                def close_recorded_environment():
                    # Release the recording context before EGL teardown.
                    self.close()
                    return previous_close()
                env.close = close_recorded_environment
        view = self._observation_view
        d = view.refresh(env.sim)
        if getattr(self, 'render_images', True):
            img = view.render(width=IMG_WH, height=IMG_WH, camera_name=CAM_BASE)
            wri = view.render(width=IMG_WH, height=IMG_WH, camera_name=CAM_WRIST)
        else:
            # Human sessions defer RGB: scripts/backfill_images.py re-renders it
            # bit-identically from the recorded integration states.
            img = wri = DEFERRED_IMAGE
        arm = [float(d.qpos[a]) for a in ctrl.arm_adr]
        fl = np.asarray(d.get_body_xpos("gripper0_right_leftfinger"), float)
        fr = np.asarray(d.get_body_xpos("gripper0_right_rightfinger"), float)
        grip = float(np.linalg.norm(fr - fl))
        bxy = np.asarray(d.get_body_xpos("mobilebase0_base")[:2], float)
        R = np.asarray(d.get_body_xmat("mobilebase0_base"), float).reshape(3, 3)
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        torso = float(d.qpos[ctrl.torso_adr]) if ctrl.torso_adr is not None else 0.0
        ee = np.asarray(d.get_site_xpos("gripper0_right_grip_site"), float)
        try:
            import robosuite.utils.transform_utils as T
            quat = np.asarray(T.mat2quat(np.asarray(
                d.get_site_xmat("gripper0_right_grip_site"), float).reshape(3, 3)), float)
        except Exception:
            quat = np.zeros(4)
        state = np.concatenate([arm, [grip], bxy, [np.cos(yaw), np.sin(yaw)], [torso],
                                ee, quat]).astype(np.float32)
        priv = []
        for o in getattr(self.reader, "obj_specs", []):
            try:
                priv.extend([float(x) for x in d.get_body_xpos(o["name"] + "_main")])
                priv.extend([float(x) for x in d.get_body_xquat(o["name"] + "_main")])
            except Exception:
                priv.extend([0.0] * 7)
        for _hn, fx in sorted(self.fixtures.items()):
            try:
                priv.append(float(ctrl.slide_open_frac(fx)))
            except Exception:
                priv.append(0.0)
        from types import SimpleNamespace
        _col, _colmm = _frame_collision(SimpleNamespace(sim=view.sim))
        return {"image": np.ascontiguousarray(img, dtype=np.uint8),
                "wrist_image": np.ascontiguousarray(wri, dtype=np.uint8),
                "state": state, "priv": np.asarray(priv, dtype=np.float32),
                "collide": bool(_col), "collide_mm": int(_colmm)}

    def close(self):
        if getattr(self,'_observation_view',None) is not None:
            self._observation_view.close()
            self._observation_view = None


from pamm.asset_semantics import GROUPS as ASSET_POOLS


def _pick_assets(seed, tidy=None):
    """Sample assets by seed and install their group mappings for this episode."""
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    used = {}
    for g in sorted(ASSET_POOLS):
        a = str(rng.choice(ASSET_POOLS[g]))
        PT.GROUP_TO_OBJGROUP[g] = a
        used[g] = a
    if tidy:
        by_group = {}
        for o in tidy:
            by_group.setdefault(o["group"], []).append(o["name"])
        per_obj = {}
        for g, names in by_group.items():
            pool = list(ASSET_POOLS.get(g) or [used.get(g)])
            if len(pool) >= len(names):
                picks = [str(x) for x in rng.choice(pool, size=len(names), replace=False)]
            else:
                picks = [str(rng.choice(pool)) for _ in names]
            for nm, a2 in zip(names, picks):
                per_obj[nm] = a2
        used["per_object"] = per_obj
    return used


def _grip_contacts(env, body):
    """Count finger and pad contacts with the named body. A missing body returns -1."""
    m, d = env.sim.model, env.sim.data
    try:
        bid = int(m.body_name2id(body))
    except Exception:
        return -1
    n = 0
    for i in range(int(d.ncon)):
        c = d.contact[i]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if b1 != bid and b2 != bid:
            continue
        nm = m.body_id2name(b2 if b1 == bid else b1) or ""
        if "finger" in nm or "pad" in nm:
            n += 1
    return n


def _grasp_failure(env, ctrl, body, pick_ok):
    """Classify the grasp outcome before placement and return its measurements."""
    ncon = _grip_contacts(env, body)
    try:
        dist = float(np.linalg.norm(np.asarray(ctrl.obj_pos(body), float)
                                    - np.asarray(ctrl.eef(), float)))
    except Exception:
        dist = -1.0
    detail = {"grip_contacts": int(ncon), "d_obj_eef": round(dist, 4)}
    if not pick_ok:
        result = getattr(ctrl, 'last_pick_result', {})
        detail['pick_evidence'] = result
        return result.get('reason', 'pick_fail'), detail
    if not _is_holding(env, ctrl, body):
        return "dropped", detail
    return None, detail


def _is_holding(env, ctrl, body):
    """Check the gripper attachment and physical finger contacts for this body."""
    if getattr(ctrl, "_sticky_body", None) == body:
        return True
    return _grip_contacts(env, body) > 0


_HOLD_RUN = {}


def _holding(env, ctrl, body, zero_need=5):
    """Track whether the gripper still holds the object during placement."""
    if _is_holding(env, ctrl, body):
        _HOLD_RUN[body] = 0
        return True
    _run = _HOLD_RUN.get(body, 0) + 1
    _HOLD_RUN[body] = _run
    return _run < int(zero_need)


MOVABLE_HOMES = ("tray",)


def movable_body(home):
    return "c_%s_main" % home


def movable_place_target(env, ctrl, home, slot=0, n_slots=1, body=None, diagnostics=None):
    from pamm.tray_geometry import place_target
    if body is None:
        return ctrl.obj_pos(movable_body(home)).copy()
    return place_target(env, ctrl, body, "c_" + home, slot, n_slots, diagnostics=diagnostics)


def home_inside(env, oname, home, fx):
    """Check whether the object has reached its fixture or movable container."""
    from pamm.home_status import evaluate_home
    return bool(evaluate_home(env, oname, fx, home))


def _xy_on_counter(env, xy, z=1.0):
    """Check whether the XY point projects onto a counter or table."""
    return _which_counter(env, xy, z=z) is not None


def _which_counter(env, xy, z=1.0):
    """Return the name of the counter under the XY point, or None outside the work surfaces."""
    import robocasa.utils.object_utils as _OU
    for _nm, _fx in env.fixtures.items():
        _t = type(_fx).__name__.lower()
        if not (any(_k in _t for _k in ("counter", "island"))
                or _nm.lower().startswith("dining")):
            continue
        try:
            if _OU.point_in_fixture(point=[float(xy[0]), float(xy[1]), float(z)],
                                    fixture=_fx, only_2d=True):
                return _nm
        except Exception:
            continue
    return None


def _qmul_z(q, theta):
    """四元数(w,x,y,z) 绕世界 z 轴旋转 theta 弧度(增广的小角度朝向扰动用)。"""
    h = 0.5 * float(theta)
    w1, x1, y1, z1 = np.cos(h), 0.0, 0.0, np.sin(h)
    w2, x2, y2, z2 = q
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def perturb_poses(env, ctrl, tidy_names, rng, obj_delta=0.12, yaw_delta=0.35):
    """Perturb object positions and yaw on their supports."""
    m = env.sim.model
    d = env.sim.data
    _orig = {}
    for nm in tidy_names:
        try:
            bid = int(m.body_name2id(nm + "_main"))
        except Exception:
            continue
        jadr = int(m.body_jntadr[bid])
        if jadr < 0 or int(m.jnt_type[jadr]) != 0:          # mjJNT_FREE
            continue
        adr = int(m.jnt_qposadr[jadr])
        _orig[adr] = np.array(d.qpos[adr:adr + 7], float)
    _b0 = (float(d.qpos[ctrl.bf]), float(d.qpos[ctrl.bs]))
    for _try in range(5):
        for adr, q in _orig.items():
            d.qpos[adr:adr + 7] = q
        d.qpos[ctrl.bf], d.qpos[ctrl.bs] = _b0
        for adr in _orig:
            d.qpos[adr + 0] += float(rng.uniform(-obj_delta, obj_delta))
            d.qpos[adr + 1] += float(rng.uniform(-obj_delta, obj_delta))
            d.qpos[adr + 3:adr + 7] = _qmul_z(d.qpos[adr + 3:adr + 7],
                                              float(rng.uniform(-yaw_delta, yaw_delta)))
        env.sim.forward()
        ok = True
        if float(ctrl.base_body_penetration(skip_inner=False)) < -0.025:
            ok = False
        for nm in tidy_names:
            try:
                obj = env.objects[nm]
                bid = int(m.body_name2id(nm + "_main"))
                pos = np.array(d.body_xpos[bid], float)
                import robosuite.utils.transform_utils as _T
                quat = _T.convert_quat(np.array(d.body_xquat[bid], float), to="xyzw")
                pts = np.array(obj.get_bbox_points(trans=pos, rot=quat), float)
            except Exception:
                continue
            if float(pos[2]) < 0.5:
                ok = False
            for _p in pts:
                if not _xy_on_counter(env, _p[:2]):
                    ok = False
                    break
        _pp = []
        for nm in tidy_names:
            try:
                _pp.append(np.asarray(ctrl.obj_pos(nm + "_main"), float)[:2])
            except Exception:
                continue
        for _i in range(len(_pp)):
            for _j in range(_i + 1, len(_pp)):
                if float(np.linalg.norm(_pp[_i] - _pp[_j])) < 0.08:
                    ok = False
        if ok:
            return True
    for adr, q in _orig.items():
        d.qpos[adr:adr + 7] = q
    d.qpos[ctrl.bf], d.qpos[ctrl.bs] = _b0
    env.sim.forward()
    return False


def check_item_spacing(env, ctrl, tidy, item_gap=0.13, appl_gap=0.12):
    """Return object pairs and appliance clearances that violate the spacing thresholds."""
    m, d = env.sim.model, env.sim.data
    abox = {}
    for nm, fx in env.fixtures.items():
        t = type(fx).__name__.lower()
        if not any(k in t for k in ("coffee", "toaster", "microwave",
                                    "blend", "mixer", "kettle", "paper")):
            continue
        try:
            lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
            for g in range(m.ngeom):
                gn = m.geom_id2name(g) or ""
                if nm not in gn:
                    continue
                gz = float(d.geom_xpos[g][2])
                if not (0.7 < gz < 1.45):
                    continue
                gt = int(m.geom_type[g])
                gp = np.asarray(d.geom_xpos[g], float)
                if gt == 7:
                    mid = int(m.geom_dataid[g])
                    va = int(m.mesh_vertadr[mid]); vn = int(m.mesh_vertnum[mid])
                    vv = np.asarray(m.mesh_vert[va:va + vn], float)
                    Rg = np.array(d.geom_xmat[g], float).reshape(3, 3)
                    wv = gp + (Rg @ vv.T).T
                    glo, ghi = wv.min(0), wv.max(0)
                else:
                    gs = np.array(m.geom_size[g], float)
                    gh = (np.abs(np.array(d.geom_xmat[g], float).reshape(3, 3)) @ gs
                          if gt == 6 else np.full(3, float(m.geom_rbound[g])))
                    glo, ghi = (gp - gh), (gp + gh)
                lo = np.minimum(lo, glo[:2])
                hi = np.maximum(hi, ghi[:2])
            if bool(np.isfinite(lo).all()):
                abox[nm] = (lo, hi)
        except Exception:
            continue
    close = []
    for i, o1 in enumerate(tidy):
        try:
            p1 = np.asarray(ctrl.obj_pos(o1["name"] + "_main")[:2], float)
        except Exception:
            continue
        for o2 in tidy[i + 1:]:
            try:
                p2 = np.asarray(ctrl.obj_pos(o2["name"] + "_main")[:2], float)
            except Exception:
                continue
            if float(np.linalg.norm(p1 - p2)) < float(item_gap):
                close.append("%s~%s" % (o1["name"], o2["name"]))
        for an, (alo, ahi) in abox.items():
            gapv = np.maximum(np.maximum(alo - p1, p1 - ahi), 0.0)
            if float(np.linalg.norm(gapv)) < float(appl_gap):
                close.append("%s~%s" % (o1["name"], an))
    return close


def _safe_putdown(env, ctrl, body, z0, fallback_xy=None):
    """Try a bounded set of counter placements to clear the gripper for the next operation."""
    from pamm.placement_geometry import counter_placement_clear
    from pamm.job_progress import WallTimeLimit

    def clear(xy):
        return counter_placement_clear(env, body, xy, lambda p: _which_counter(env, p))

    def already_open():
        # Once attachment has been released, a second place() would close the
        # fingers again. Resolve separation with open controls or stop instead.
        if getattr(ctrl, '_sticky_body', None) == body:
            return None
        from pamm.release_verify import finish_open_release
        released = finish_open_release(ctrl, body)
        return bool(released and clear(ctrl.obj_pos(body)[:2]))

    resolved = already_open()
    if resolved is not None:
        return resolved

    try:
        _cur = np.asarray(ctrl.obj_pos(body)[:2], float)
        _bxy = np.asarray(ctrl.obj_pos("mobilebase0_base")[:2], float)
        _R2 = np.asarray(ctrl._base_R(), float).reshape(3, 3)[:2, :2]
        _fwd = _bxy + _R2 @ np.array([0.45, 0.0])
        _lt = _R2 @ np.array([0.0, 0.12])
        cands = [tuple(_fwd), tuple(_fwd + _lt), tuple(_fwd - _lt), tuple(_cur)]
        if z0 is None or float(z0) < 0.5 or float(z0) > 1.3:
            return False
        for cx, cy in cands:
            resolved = already_open()
            if resolved is not None:
                return resolved
            if not clear((cx, cy)):
                continue
            tgt = np.array([float(cx), float(cy), float(z0) + 0.02])
            try:
                pr = ctrl.place(body, tgt, home_fixture=None,
                                hold_guard=lambda: _holding(env, ctrl, body),
                                release_guard=lambda: clear(ctrl.obj_pos(body)[:2]))
            except WallTimeLimit:
                raise
            except Exception:
                continue
            resolved = already_open()
            if resolved is not None:
                return resolved
            if pr in ("unreachable", "target_invalid", "dropped", "held"):
                continue
            _stk = getattr(ctrl, "_sticky_body", None)
            _pz = float(ctrl.obj_pos(body)[2])
            if (_stk is None and getattr(ctrl, "last_release", {}).get("body") == body
                    and ctrl.last_release.get("released") is True
                    and 0.3 < _pz < float(z0) + 0.15):
                print("    [putdown] %s ⇒ (%.2f, %.2f)" % (body, cx, cy), flush=True)
                return True
    except WallTimeLimit:
        raise
    except Exception as _ex:
        print("    [putdown] 异常(按失败): %s" % repr(_ex)[:60], flush=True)
    # The original pickup location provides another known support.
    if fallback_xy is not None:
        resolved = already_open()
        if resolved is not None:
            return resolved
        try:
            _fb = np.asarray(fallback_xy, float)
            if clear(_fb[:2]):
                _altp = ctrl._free_stand_near(_fb[:2])
                if _altp is not None:
                    reached, _ = ctrl.nav_to_xy(np.asarray(_altp, float), grip=1.0, facing=_fb[:2])
                    if not reached:
                        print("    [putdown] return navigation failed; skip arm placement", flush=True)
                        return False
                else:
                    return False
                ctrl.face_target(_fb[:2], grip=1.0)
                _tgtp = np.array([float(_fb[0]), float(_fb[1]), float(z0) + 0.02])
                _prp = ctrl.place(body, _tgtp, home_fixture=None,
                                  hold_guard=lambda: _holding(env, ctrl, body),
                                  release_guard=lambda: clear(ctrl.obj_pos(body)[:2]))
                resolved = already_open()
                if resolved is not None:
                    return resolved
                if _prp not in ("unreachable", "target_invalid", "dropped", "held"):
                    _stk = getattr(ctrl, "_sticky_body", None)
                    _pzp = float(ctrl.obj_pos(body)[2])
                    if (_stk is None and getattr(ctrl, "last_release", {}).get("body") == body
                            and ctrl.last_release.get("released") is True
                            and 0.3 < _pzp < float(z0) + 0.15):
                        print("    [putdown] 第5候选(拾取原位) ⇒ (%.2f, %.2f)"
                              % (float(_fb[0]), float(_fb[1])), flush=True)
                        return True
        except WallTimeLimit:
            raise
        except Exception as _ex2:
            print("    [putdown] 第5候选异常(按失败): %s" % repr(_ex2)[:60], flush=True)
    print("    [putdown] 全部候选点(含拾取原位)均不可用 ⇒ 交接闸将中止回合",
          flush=True)
    return False


def execute_plan(env, ctrl, home_of, src_fx, on_action=None, recs_out=None,
                 frame_now=None, fail_out=None, drop_frames=None):
    """Execute the plan's pick, stage and place operations and record each outcome."""
    from collections import Counter
    n_by_home = Counter(home_of.values())
    slot_by_home = {k: 0 for k in n_by_home}
    # Keep settled staging positions across actions for each destination.
    stage_at = {}
    from pamm.stage_semantics import stage_groups, are_mates
    semantic_specs = getattr(ctrl, "_semantic_specs", {})
    target_preference = getattr(ctrl, "_target_preference", "C")
    stage_keys = stage_groups(semantic_specs, target_preference)
    _pre_pick = {}
    _failed_objs = set()
    _HOLD_RUN.clear()
    recs = recs_out if recs_out is not None else []
    _z0 = {name + "_main": float(ctrl.obj_pos(name + "_main")[2]) for name in home_of}
    _pending_hold = None
    recovery_count = 0
    recovery_triggers = {}
    failed_recoveries = set()

    def recover(held_body, fallback, plan_i, reason):
        nonlocal recovery_count
        if held_body in failed_recoveries:
            raise CarryConflict("recovery_already_exhausted_" + held_body)
        trigger_frame = int(frame_now()) if frame_now is not None else None
        recovery_triggers.setdefault((plan_i, held_body), trigger_frame)
        recovery_count += 1
        recovery_i = -recovery_count
        held_obj = held_body.removesuffix("_main")
        if on_action is not None:
            on_action(recovery_i, "recovery", held_obj, "counter")
        record = dict(i=recovery_i, kind="recovery", obj=held_obj, home="counter",
                      plan_i=plan_i, reason=reason, released=False, pick_ok=None,
                      inside=None, skipped=False, fail_mode="recovery_interrupted",
                      trigger_frame=trigger_frame)
        recs.append(record)  # Preserve the segment even if StepCap interrupts it.
        ok = _safe_putdown(env, ctrl, held_body, _z0.get(held_body), fallback)
        record.update(released=bool(ok), fail_mode=None if ok else "recovery_failed",
                      obj_end=[round(float(x), 3) for x in ctrl.obj_pos(held_body)])
        if not ok:
            failed_recoveries.add(held_body)
        return ok

    live_planner = ctrl._live_planner

    def live_actions():
        nonlocal recovery_count
        for index in range(4*len(live_planner.specs)):
            remaining = [name for name in live_planner.specs
                         if name not in live_planner.placed_attempts and not live_planner.home(name)]
            if not remaining:
                return
            if index and _pending_hold is None and getattr(ctrl, "_sticky_body", None) is None and not ctrl.gripper_holding_anything():
                recovery_count += 1
                record = dict(i=-recovery_count, kind="navigation_prepare", obj="robot", home="none",
                              pick_ok=None, inside=None, skipped=False, fail_mode="prepare_interrupted")
                recs.append(record)
                if on_action is not None:
                    on_action(record["i"], record["kind"], record["obj"], record["home"])
                from pamm.navigation_prepare import reset_for_navigation
                ok = reset_for_navigation(ctrl)
                from copy import deepcopy
                record.update(reset_ok=bool(ok), fail_mode=None if ok else "prepare_reset_failed",
                              preparation=deepcopy(getattr(ctrl, 'last_navigation_preparation', None)))
                if not ok:
                    raise CarryConflict("navigation_prepare_reset_failed")
            # Recompute all costs only after the actual arm state is ready.
            action = live_planner.next_action()
            if action is None:
                return
            first_record = len(recs)
            first_frame = int(frame_now()) if frame_now is not None else None
            decision = live_planner.decisions[-1]
            ctrl._active_decision_id = decision['decision_id']
            from pamm.pick_approach import selected_route
            ctrl._planned_pick_route = selected_route(ctrl, action[1]+'_main', decision['routes'][action[1]])
            yield action
            end_frame = int(frame_now()) if frame_now is not None else None
            records = [r for r in recs[first_record:] if r.get('kind') == action[0]
                       and r.get('obj') == action[1]]
            result = records[-1] if records else dict(fail_mode='action_result_missing')
            if records:
                result.update(decision_id=decision['decision_id'], attempt=decision['attempt'],
                              t0=first_frame, t1=end_frame)
                from pamm.operation_outcomes import operation_outcome
                result['operation_outcome'] = operation_outcome(result, dict(t0=first_frame, t1=end_frame))
            steps = end_frame-first_frame if first_frame is not None else int(bool(result.get('pick_ok')))
            live_planner.report_execution(result, steps)

    for ai, act in enumerate(live_actions()):
        kind, obj = act[0], act[1]
        body = "%s_main" % obj
        # Clear a held object before starting the next pickup.
        _conf = None
        _stk = getattr(ctrl, "_sticky_body", None)
        if _stk is not None:
            _conf = _stk
        elif _pending_hold is not None:
            _conf = "%s_main" % _pending_hold
        # Finger contacts can persist after the attachment flag clears.
        if _conf is not None and kind in ("stage", "place", "place_from_stage"):
            _pd_ok = recover(_conf, _pre_pick.get(_conf.removesuffix("_main")),
                             ai, "handoff_held")
            print("  [%d/%d] 交接闸: %s 仍占爪 ⇒ 安全暂放%s"
                  % (ai + 1, len(home_of), _conf,
                     "成功" if _pd_ok else "失败 ⇒ 中止回合"), flush=True)
            if not _pd_ok:
                recs.append(dict(i=ai, kind=kind, obj=obj, home=home_of.get(obj),
                                 pick_ok=False, dz=0.0,
                                 obj_end=[round(float(x), 3) for x in ctrl.obj_pos(body)],
                                 base_end=[round(float(x), 3) for x in ctrl.obj_pos("mobilebase0_base")[:2]],
                                 d_to_tgt=-1.0, inside=None, slide=None,
                                 fail_mode="carry_conflict", skipped=True, fail_frame=-1,
                                 grip_contacts=0, d_obj_eef=0.0))
                raise CarryConflict("carry_conflict_%s" % _conf)
        if kind in ("stage", "place", "place_from_stage"):
            # These paths always call pick(), even when the next object is the
            # same one. A failed release must be resolved before any re-grasp.
            _pending_hold = None
        if kind != "close_drawer":
            try:
                _oz = float(ctrl.obj_pos(body)[2])
                if _oz < 0.30:
                    if on_action is not None:
                        on_action(ai, kind, obj, home_of.get(obj))
                    print("  [%d/%d] %-17s %s→%-7s 物体在地面(z=%.2f) 跳过"
                          % (ai + 1, len(home_of), kind, obj, home_of.get(obj, "-"), _oz), flush=True)
                    recs.append(dict(i=ai, kind=kind, obj=obj, home=home_of.get(obj),
                                     pick_ok=False, dz=0.0,
                                     obj_end=[round(float(x), 3) for x in ctrl.obj_pos(body)],
                                     base_end=[round(float(x), 3) for x in ctrl.obj_pos("mobilebase0_base")[:2]],
                                     d_to_tgt=-1.0, inside=None, slide=0.0,
                                     fail_mode="object_on_floor", skipped=True, fail_frame=-1,
                                     grip_contacts=0, d_obj_eef=0.0))
                    _failed_objs.add(obj)
                    continue
            except Exception:
                pass
        if drop_frames is not None:
            drop_frames.pop(body, None)
        if on_action is not None:
            on_action(ai, kind, obj, home_of.get(obj))
        tgt, ins, sf = None, None, 0.0        # 供两分支共用一条打印语句
        ins_diag = None
        fmode, fdet, skipped = None, {}, False    # 失败模式 / 细节 / 是否跳过了放置
        if kind == "stage":
            p = ctrl.obj_pos(body).copy()                    # 暂存前物体所在(台面)世界坐标
            _pre_pick[obj] = p[:2].copy()
            # Functional and Categorical staging uses the object's component to select its partners.
            _component_stage = target_preference in ("F", "C")
            _home_xy = None
            if not _component_stage:
                try:
                    _fxh = home_fx(env, home_of.get(obj))
                    _home_xy = np.asarray(
                        ctrl.obj_pos(getattr(_fxh, "name", "") + "_main")[:2], float)
                except Exception:
                    _home_xy = None
            _cands = []
            _mate_xy = None
            for _on in home_of:
                if not are_mates(semantic_specs, target_preference, obj, _on):
                    continue
                try:
                    _oz = float(ctrl.obj_pos(_on + "_main")[2])
                except Exception:
                    continue
                if _oz < 0.5 or _on in _failed_objs:
                    continue
                try:
                    _hn_o = home_of.get(_on)
                    if home_inside(env, _on, _hn_o, home_fx(env, _hn_o)):
                        print("    [stage] 聚拢参考跳过 %s(已归位 %s)"
                              % (_on, _hn_o), flush=True)
                        continue
                except Exception:
                    pass
                try:
                    _op_xy = ctrl.obj_pos(_on + "_main")[:2]
                except Exception:
                    continue
                if ctrl._free_stand_near(_op_xy) is not None:
                    if _home_xy is None and not _component_stage:
                        _mate_xy = _op_xy.copy()
                        break
                    _cands.append((_on, _op_xy.copy()))
            if _component_stage:
                from pamm.stage_semantics import component_gain
                _positions = {n: ctrl.obj_pos(n + "_main").copy() for n in semantic_specs}
                _homes = {n: home_inside(env, n, home_of[n], home_fx(env, home_of[n]))
                          for n in semantic_specs}
                _history = live_planner.history
                from pamm.stage_preflight import stage_targets
                _stage_search = []
                _planned_targets = stage_targets(ctrl, semantic_specs, target_preference, obj,
                    sorted({n for n, xy in _cands}), _positions, _homes,
                    lambda point: _which_counter(env, point), _history,
                    min_move=0.35,
                    gap=0.04, diagnostics=_stage_search)
                if not _planned_targets:
                    recs.append(dict(i=ai, kind=kind, obj=obj, home=home_of.get(obj),
                        pick_ok=False, dz=0., obj_end=p.tolist(), inside=None,
                        fail_mode="stage_no_safe_component_target", skipped=True, fail_frame=-1,
                        stage_search=_stage_search))
                    continue
                _mate_xy = _planned_targets[0]['target'][:2].copy()
                print("    [stage] %s 按 %s 分量选择合法落点 %s, 预测增益 %.6f" %
                      (obj, target_preference, _mate_xy.tolist(), _planned_targets[0]['gain']), flush=True)
            if _home_xy is not None and _cands:
                _cands.sort(key=lambda c: float(np.linalg.norm(c[1] - _home_xy)))
                _d_self = float(np.linalg.norm(np.asarray(p[:2], float) - _home_xy))
                _d_best = float(np.linalg.norm(_cands[0][1] - _home_xy))
                if _d_self <= _d_best:
                    # Keep the nearest partner as an anchor when it is already in place.
                    stage_at.setdefault(stage_keys.get(obj, ("unknown", obj)), []).append(p[:2].copy())
                    print("    [stage] %s 已是离 %s 最近者(自 %.2fm vs 同伴 %.2fm)"
                          " ⇒ 跳过搬运但登记为簇锚点(后续同簇向它靠拢)"
                          % (obj, home_of.get(obj), _d_self, _d_best), flush=True)
                    recs.append(dict(i=ai, kind=kind, obj=obj, home=home_of.get(obj),
                                     pick_ok=False, dz=0.0,
                                     obj_end=[round(float(x), 3) for x in p],
                                     base_end=[round(float(x), 3) for x in
                                               ctrl.obj_pos("mobilebase0_base")[:2]],
                                     d_to_tgt=0.0, inside=None, slide=None,
                                     fail_mode="stage_no_benefit", skipped=True,
                                     fail_frame=-1, grip_contacts=0, d_obj_eef=0.0))
                    continue
                _mate_xy = _cands[0][1].copy()
                print("    [stage] %s 聚拢参考取离 %s 最近的 %s(自 %.2fm vs 它 %.2fm)"
                      % (obj, home_of.get(obj), _cands[0][0], _d_self, _d_best),
                      flush=True)
            if _component_stage:
                tgt = _planned_targets[0]['target'].copy()
            elif _mate_xy is not None:
                from pamm.stage_semantics import mate_target
                _sp = mate_target(p, [*_mate_xy, p[2]])[:2]
                tgt = np.array([_sp[0], _sp[1], p[2]])
            elif not stage_at.get(stage_keys.get(obj, ("unknown", obj))):
                print("    [stage] 同组物品不可达 ⇒ 跳过 %s" % obj, flush=True)
                recs.append(dict(i=ai, kind=kind, obj=obj, home=home_of.get(obj),
                                 pick_ok=False, dz=0.0,
                                 obj_end=[round(float(x), 3) for x in p],
                                 base_end=[round(float(x), 3) for x in ctrl.obj_pos("mobilebase0_base")[:2]],
                                 d_to_tgt=0.0, inside=None, slide=None,
                                 fail_mode="stage_skipped", skipped=True, fail_frame=-1,
                                 grip_contacts=0, d_obj_eef=0.0))
                continue
            else:
                tgt = np.array([p[0], p[1] + 0.12, p[2]])
            # Use the settled position of the first object as the staging anchor.
            _key = stage_keys.get(obj, ("unknown", obj))
            _anc = stage_at.get(_key)
            if _anc and not _component_stage:
                _a0 = _anc[0]
                _v = p[:2] - _a0
                _ax = 0 if abs(float(_v[0])) >= abs(float(_v[1])) else 1
                _cand = _a0.copy()
                # Space subsequent objects by their projected footprints.
                _step_ax = 0.18
                try:
                    from pamm.motion_primitives import _obj_footprint_half as _ofh
                    _u_ax = np.zeros(2)
                    _u_ax[_ax] = 1.0
                    _w_ax = np.zeros(2)
                    _w_ax[1 - _ax] = 1.0
                    _hu_ax, _ = _ofh(env, body, _u_ax, _w_ax)
                    _step_ax = max(0.18, 2.0 * float(_hu_ax)
                                   + 0.04)
                    if _step_ax > 0.185:
                        print("    [stage] 槽距按足迹放大: 半宽%.3f ⇒ 槽距%.2fm"
                              % (float(_hu_ax), _step_ax), flush=True)
                except Exception as _e_fp:
                    print("    [stage] 足迹取值失败(%r) ⇒ 沿用固定槽距 0.18"
                          % (_e_fp,), flush=True)
                _cand[_ax] += _step_ax * len(_anc) * (1.0 if float(_v[_ax]) >= 0 else -1.0)
                _carry = float(np.linalg.norm(_cand - p[:2]))
                if _carry <= 1.2:
                    tgt = np.array([_cand[0], _cand[1], p[2]])
                    print("    [stage] 簇 %s 第%d个: 原距锚点 %.2fm ⇒ 落点距锚点 %.2fm (搬 %.2fm)"
                          % (_key, len(_anc) + 1, float(np.linalg.norm(_v)),
                             float(np.linalg.norm(_cand - _a0)), _carry), flush=True)
            _mv_th = 0.35
            _mv = float(np.linalg.norm(np.asarray(tgt[:2], float) - p[:2]))
            if _mv < _mv_th:
                print("    [stage] %s 位移仅 %.3fm(<%.2f) ⇒ 跳过聚拢(原地, 无收益)"
                      % (obj, _mv, _mv_th), flush=True)
                recs.append(dict(i=ai, kind=kind, obj=obj,
                                 home=home_of.get(obj), pick_ok=False, dz=0.0,
                                 obj_end=[round(float(x), 3) for x in p],
                                 base_end=[round(float(x), 3) for x in
                                           ctrl.obj_pos("mobilebase0_base")[:2]],
                                 d_to_tgt=round(_mv, 3), inside=None,
                                 slide=None, fail_mode="stage_no_move",
                                 skipped=True, fail_frame=-1,
                                 grip_contacts=0, d_obj_eef=0.0))
                continue
            try:
                _cs = _which_counter(env, p[:2])
                _ct = _which_counter(env, np.asarray(tgt[:2], float))
                print(f"    [stage] {obj} source={_cs} candidate={_ct}", flush=True)
            except Exception as _be:
                print("    [stage-块] 取值失败 %r" % (_be,), flush=True)
            # Check the staging target against objects already on the support.
            _slot_th = 0.13
            if _slot_th > 0.0:
                from pamm.placement_geometry import object_bounds, supported, separated
                _gap_sl = 0.04
                _own_bounds = object_bounds(env, body)
                _occ = []
                # Include distractors too; action lists can contain fixture names.
                for _on2 in env.objects:
                    if _on2 == obj:
                        continue
                    _q2 = ctrl.obj_pos(_on2 + "_main")
                    if float(_q2[2]) >= 0.5:
                        _occ.append(object_bounds(env, _on2 + "_main"))
                _t0 = np.asarray(tgt[:2], float)
                _step_sl = max(_slot_th, float(np.max(_own_bounds[1] - _own_bounds[0])) + _gap_sl)
                _cands = [_t0]
                for _kk in (1, 2):
                    for _dv in (np.array([1., 0.]), np.array([0., 1.]),
                                np.array([-1., 0.]), np.array([0., -1.])):
                        _cands.append(_t0 + _dv * (_step_sl * _kk))
                _free_xy = None
                for _cxy in _cands:
                    _placed_bounds = _own_bounds + (_cxy - p[:2])
                    if not supported(_placed_bounds, lambda q: _which_counter(env, q)):
                        continue
                    if all(separated(_placed_bounds, bounds, _gap_sl) for bounds in _occ):
                        _free_xy = _cxy
                        break
                if _free_xy is None:
                    print("    [stage] 落点 %s 及邻近空槽全被占(近邻%d个) ⇒ 跳过 %s"
                          % (np.round(_t0, 2), len(_occ), obj), flush=True)
                    recs.append(dict(i=ai, kind=kind, obj=obj, home=home_of.get(obj),
                                     pick_ok=False, dz=0.0,
                                     obj_end=[round(float(x), 3) for x in p],
                                     base_end=[round(float(x), 3) for x in
                                               ctrl.obj_pos("mobilebase0_base")[:2]],
                                     d_to_tgt=0.0, inside=None, slide=None,
                                     fail_mode="stage_slot_blocked", skipped=True,
                                     fail_frame=-1, grip_contacts=0, d_obj_eef=0.0))
                    continue
                if float(np.linalg.norm(_free_xy - _t0)) > 1e-6:
                    print("    [stage] %s 落点被占 ⇒ 挪 %.2fm 到空槽 %s"
                          % (obj, float(np.linalg.norm(_free_xy - _t0)),
                             np.round(_free_xy, 2)), flush=True)
                    tgt = np.array([_free_xy[0], _free_xy[1], tgt[2]])
            if _component_stage:
                from pamm.support_relations import prediction_context
                _actual_gain = component_gain(semantic_specs, target_preference, _positions,
                    obj, tgt, _homes, _history,
                    **prediction_context(env, lambda xy: _which_counter(env, xy)))
                if _actual_gain <= 1e-9:
                    recs.append(dict(i=ai, kind=kind, obj=obj, home=home_of.get(obj),
                        pick_ok=False, dz=0., obj_end=p.tolist(), inside=None,
                        fail_mode="stage_slot_erased_component_gain", skipped=True,
                        predicted_component_gain=_actual_gain, fail_frame=-1))
                    continue
            if not _xy_on_counter(env, tgt):
                print("    [stage] 落点 %s 不在台面上 ⇒ 跳过 %s"
                      % (np.round(np.asarray(tgt[:2], float), 2), obj), flush=True)
                recs.append(dict(i=ai, kind=kind, obj=obj, home=home_of.get(obj),
                                 pick_ok=False, dz=0.0,
                                 obj_end=[round(float(x), 3) for x in p],
                                 base_end=[round(float(x), 3) for x in ctrl.obj_pos("mobilebase0_base")[:2]],
                                 d_to_tgt=0.0, inside=None, slide=None,
                                                 fail_mode="stage_target_off_counter", skipped=True, fail_frame=-1,
                                 grip_contacts=0, d_obj_eef=0.0))
                continue
            _d_obj_tgt = float(np.linalg.norm(
                ctrl.obj_pos(body)[:2] - np.asarray(tgt[:2], float)))
            _stand_stage = (_planned_targets[0]['stand'] if _component_stage else
                            ctrl._free_stand_near(np.asarray(tgt[:2], float)))
            if _stand_stage is None:
                print("    [stage] 落点 %s 无经验证站位(距物 %.2fm) ⇒ 跳过 %s"
                      % (np.round(np.asarray(tgt[:2], float), 2), _d_obj_tgt, obj),
                      flush=True)
                recs.append(dict(i=ai, kind=kind, obj=obj, home=home_of.get(obj),
                                 pick_ok=False, dz=0.0,
                                 obj_end=[round(float(x), 3) for x in ctrl.obj_pos(body)],
                                 base_end=[round(float(x), 3) for x in ctrl.obj_pos("mobilebase0_base")[:2]],
                                 d_to_tgt=round(_d_obj_tgt, 3), inside=None, slide=None,
                                 fail_mode="stage_unreachable", skipped=True, fail_frame=-1,
                                 grip_contacts=0, d_obj_eef=0.0))
                continue
            from pamm.stage_preflight import verify_stage
            stage_home = home_of[obj]
            home_position = (ctrl.obj_pos(movable_body(stage_home)) if stage_home in MOVABLE_HOMES
                             else container_place_target(env, home_fx(env, stage_home)))
            _stage_trials = (_planned_targets if _component_stage else
                             [dict(target=np.asarray(tgt), stand=_stand_stage)])
            _stage_evidence = []
            for _stage_candidate in _stage_trials:
                tgt = _stage_candidate['target'].copy()
                _stand_stage = _stage_candidate['stand'].copy()
                _candidate_diagnostics = {}
                stage_ok, stage_reason = verify_stage(ctrl, body, tgt, _stand_stage,
                    src_fx.get(obj), lambda point: _which_counter(env, point), home_position,
                    home_fixture=None if stage_home in MOVABLE_HOMES else home_fx(env, stage_home),
                    diagnostics=_candidate_diagnostics)
                _stage_evidence.append(dict(target=tgt.tolist(), stand=_stand_stage.tolist(),
                                            passed=stage_ok, reason=stage_reason,
                                            diagnostics=_candidate_diagnostics))
                print("    [stage-preflight] %s %s" % (obj, _stage_evidence[-1]), flush=True)
                if stage_ok or stage_reason == 'source_pick_failed':
                    break
            if not stage_ok:
                recs.append(dict(i=ai, kind=kind, obj=obj, home=stage_home, pick_ok=False,
                    skipped=True, fail_mode="stage_preflight_" + stage_reason, fail_frame=-1,
                    inside=None, obj_end=ctrl.obj_pos(body).tolist(), stage_preflight=_stage_evidence))
                continue
            gr = ctrl.pick(body, src_fixture=src_fx.get(obj))
            fmode, fdet = _grasp_failure(env, ctrl, body, bool(gr[0]))
            if fmode is None:
                ctrl._watch_body = body                      # 逐帧监视窗口: 已抓起、尚未松爪
                # Verify the grasp before driving to the staging surface.
                _d_now_s = float(np.linalg.norm(
                    ctrl.obj_pos("mobilebase0_base")[:2] - np.asarray(tgt[:2], float)))
                _ok_s = True
                if _d_now_s > 0.60 and _stand_stage is not None:
                    _ori_pre = ctrl.grip_ori_report()
                    from pamm.counter_placement import navigate_to_counter
                    _ok_s, _tv_s = navigate_to_counter(ctrl,tgt,_stand_stage)
                    _oa = _ori_pre
                    _ob = ctrl.grip_ori_report()
                    print("    [stage] 持物导航到暂存站位 %s: ok=%s 行程%.2fm"
                          " (距落点 %.2fm ⇒ %.2fm) | 姿态 tilt %.0f→%.0f"
                          " 相对锚 %.0f→%.0f 指连线yaw %.0f→%.0f"
                          % (np.round(np.asarray(_stand_stage, float), 2), _ok_s, _tv_s,
                             _d_now_s,
                             float(np.linalg.norm(
                                 ctrl.obj_pos("mobilebase0_base")[:2]
                                 - np.asarray(tgt[:2], float))),
                             _oa[0], _ob[0], _oa[1], _ob[1], _oa[2], _ob[2]),
                          flush=True)
                from pamm.counter_placement import place_on_counter
                pr = "unreachable" if not _ok_s else place_on_counter(ctrl, body, tgt,
                                lambda q: _which_counter(env, q),
                                hold_guard=lambda _b=body: _holding(env, ctrl, _b))
                ctrl._watch_body = None
                if pr in ("unreachable", "target_invalid"):
                    if not recover(body, p[:2], ai, "stage_" + pr):
                        _pending_hold = obj
                    fmode, skipped = "stage_unreachable", True
                    fdet = {"grip_contacts": _grip_contacts(env, body)}
                elif pr == "dropped":
                    fmode, skipped = "dropped_in_place", True
                    fdet = {"grip_contacts": _grip_contacts(env, body)}
                elif pr == "held":
                    _pending_hold = obj
                    fmode, skipped = "stage_held", True
                    fdet = {"grip_contacts": _grip_contacts(env, body)}
                else:
                    # Record the object's settled position for the next placement.
                    _land = np.asarray(ctrl.obj_pos(body)[:2], float).copy()
                    if _xy_on_counter(env, _land):
                        stage_at.setdefault(_key, []).append(_land)
                        ctrl._staged_objects = getattr(ctrl, "_staged_objects", set()) | {obj}
                        surface_name = _which_counter(env, _land)
                        if surface_name is not None:
                            src_fx[obj] = env.fixtures[surface_name]
                            for cfg in env.object_cfgs:
                                if cfg['name'] == obj:
                                    cfg['placement']['fixture'] = surface_name
                            from pamm.counter_placement import bind_released_pick_stand
                            # A new measured landing invalidates the original
                            # grasp/exit pose. Record the actual release stand;
                            # future route planning rechecks its whole approach.
                            bind_released_pick_stand(ctrl, body)
                            ctrl._stage_landings = dict(getattr(ctrl, '_stage_landings', {}))
                            ctrl._stage_landings[obj] = dict(position=ctrl.obj_pos(body).tolist(),
                                source_surface=surface_name, stand=ctrl.spawn_stands[body]['stand'],
                                decision_id=getattr(ctrl, '_active_decision_id', None))
                    else:
                        print("    [stage] 实测落点 %s 不在台面 ⇒ 不登记锚点"
                              % np.round(_land, 2), flush=True)
            else:
                skipped = True
        else:  # place / place_from_stage
            home = home_of[obj]
            fx = home_fx(env, home)
            _mov = home in MOVABLE_HOMES
            if not _mov and home.startswith("drawer") and ctrl.slide_open_frac(fx) < .3:
                if fail_out is not None:
                    fail_out.append(dict(i=ai, kind=kind, obj=obj, mode="drawer_accidentally_closed",
                                         frame=int(frame_now()) if frame_now else -1))
                raise CarryConflict("drawer_accidentally_closed_" + home)
            _pre_pick_pos = ctrl.obj_pos(body).copy()
            _pre_pick[obj] = _pre_pick_pos[:2].copy()
            if home.startswith('drawer'):
                available, capacity = exposed_place_target(env, ctrl, fx, body,
                    slot=slot_by_home[home], n_slots=n_by_home[home])
                if available is None:
                    recs.append(dict(i=ai, kind=kind, obj=obj, home=home, pick_ok=False,
                        inside=False, skipped=True, fail_mode='prepick_capacity_unavailable',
                        fail_frame=-1, capacity=capacity, obj_end=_pre_pick_pos.tolist()))
                    continue
            elif home == 'tray':
                from pamm.tray_geometry import group_capacity
                from pamm.home_status import evaluate_home
                pending = [n for n,h in home_of.items() if h=='tray'
                           and not evaluate_home(env,n,None,'tray',ctrl)]
                available, capacity = group_capacity(env, pending)
                if not available:
                    recs.append(dict(i=ai, kind=kind, obj=obj, home=home, pick_ok=False,
                        inside=False, skipped=True, fail_mode='prepick_capacity_unavailable',
                        fail_frame=-1, capacity=capacity, obj_end=_pre_pick_pos.tolist()))
                    continue
            gr = ctrl.pick(body, src_fixture=src_fx.get(obj))
            slot = slot_by_home[home]; slot_by_home[home] = slot + 1
            # Sliding drawers accept placements through their exposed opening.
            _tdiag = None
            if _mov:
                _tdiag = {}
                tgt = movable_place_target(env, ctrl, home, slot=slot,
                                           n_slots=n_by_home[home], body=body, diagnostics=_tdiag)
            elif home.startswith("drawer"):
                tgt, _tdiag = exposed_place_target(env, ctrl, fx, body, slot=slot,
                                                   n_slots=n_by_home[home])
            else:
                tgt = container_place_target(env, fx, slot=slot,
                                             n_slots=n_by_home[home])
            fmode, fdet = _grasp_failure(env, ctrl, body, bool(gr[0]))
            if fmode is None and tgt is None:
                # Move the held object to a recovery surface when the opening has no valid placement.
                print("    [place] 暴露开口容不下 %s: %s ⇒ target_invalid"
                      % (obj, _tdiag), flush=True)
                if not recover(body, _pre_pick.get(obj), ai, "target_invalid"):
                    _pending_hold = obj
                fmode, skipped = "target_invalid", True
                fdet = {"grip_contacts": _grip_contacts(env, body)}
            if fmode is None:
                ctrl._watch_body = body                  # 逐帧监视窗口: 已抓起、尚未松爪
                _mov_nav_ok = True
                if _mov:
                    from pamm.navigation_cost import choose_destination_stand
                    ctrl.retreat_from_fixture()
                    stand = choose_destination_stand(ctrl, ctrl.obj_pos(movable_body(home)))
                    if stand is not None:
                        _mov_nav_ok, _ = ctrl.nav_to_xy(stand, grip=1.0,
                                                       facing=ctrl.obj_pos(movable_body(home))[:2])
                    else:
                        _mov_nav_ok = False
                if not _mov_nav_ok:
                    pr = "unreachable"
                elif _mov:
                    from pamm.tray_placement import verified_place
                    pr = verified_place(ctrl, body, lambda: _holding(env, ctrl, body), slot, n_by_home[home])
                    print("    [tray-cycle]", ctrl.last_tray_placement, flush=True)
                else:
                    if home.startswith("drawer"):
                        def retarget(_fx=fx, _b=body, _s=slot, _n=n_by_home[home], _o=obj):
                            point, detail = exposed_place_target(env, ctrl, _fx, _b, slot=_s, n_slots=_n)
                            if point is None:
                                print("    [place] 重算落点不可行 %s: %s" % (_o, detail), flush=True)
                            return point
                    else:
                        retarget = None
                    pr = ctrl.place(body, tgt, home_fixture=fx,
                                    hold_guard=lambda _b=body: _holding(env, ctrl, _b),
                                    retarget=retarget)
                ctrl._watch_body = None
                if pr in ("unreachable", "target_invalid"):
                    if not recover(body, _pre_pick_pos[:2], ai, "place_" + pr):
                        _pending_hold = obj
                    fmode, skipped = ("place_unreachable" if pr == "unreachable"
                                      else "target_invalid"), True
                    fdet = {"grip_contacts": _grip_contacts(env, body)}
                elif pr == "dropped":
                    fmode, skipped = "dropped_in_place", True
                    fdet = {"grip_contacts": _grip_contacts(env, body)}
                elif pr == "held":
                    _pending_hold = obj
                    fmode, skipped = "place_still_held", True
                    fdet = {"grip_contacts": _grip_contacts(env, body)}
                else:
                    ins = home_inside(env, obj, home, fx)
                    if ins is False and not _mov and fx is not None:
                        try:
                            ins_diag = inside_margins(env, obj, fx)
                            if ins_diag:
                                print("    [inside] %s 判不进: dx=%+.3f dy=%+.3f"
                                      " dz_lo=%+.3f dz_hi=%+.3f 腔半轴=%s"
                                      " 距腔心偏移=%s 物体半宽=%s"
                                      % (obj, ins_diag["dx"], ins_diag["dy"],
                                         ins_diag["dz_lo"], ins_diag["dz_hi"],
                                         ins_diag["half"], ins_diag.get("off_max"),
                                         ins_diag.get("half_obj")),
                                      flush=True)
                        except Exception as _exd:
                            print("    [inside] 归因失败(不阻塞): %s" % repr(_exd)[:60],
                                  flush=True)
            else:
                skipped = True
            sf = 0.0 if _mov else ctrl.slide_open_frac(fx)
        ob = ctrl.obj_pos(body)
        bxy = ctrl.obj_pos("mobilebase0_base")[:2]
        d_tgt = float(np.linalg.norm(ob - tgt)) if tgt is not None else -1.0
        from pamm.operation_outcomes import placement_evidence, operation_outcome
        evidence = placement_evidence(ctrl, obj, kind, home_of.get(obj),
            home_fx(env, home_of[obj]), lambda xy: _which_counter(env, xy))
        if fmode is None and kind in ('place', 'place_from_stage'):
            ins = True if evidence['home']['state'] == 'true' else False if evidence['home']['state'] == 'false' else None
            if ins is not True:
                fmode = 'placement_outside_home' if ins is False else 'placement_uncertain'
        from pamm.trajectory_schema import failure_boundary
        f_frame, f_frame_kind = failure_boundary(fmode,
            int(frame_now()) if frame_now is not None else None,
            drop_frames.get(body) if drop_frames is not None else None,
            recovery_triggers.get((ai, body)))
        if fmode is not None and fail_out is not None:
            fail_out.append(dict(i=ai, kind=kind, obj=obj, mode=fmode,
                                 frame=f_frame, **fdet))
        print("  [%d/%d] %-17s %s→%-7s pick=%s obj=%s d(obj,tgt)=%.3f inside=%s slide=%.2f base=%s%s"
              % (ai + 1, len(home_of), kind, obj, home_of.get(obj, "-"),
                 ("T%+.3f" % gr[1]) if gr[0] else ("F%+.3f" % gr[1]),
                 np.round(ob, 2), d_tgt, ins, sf, np.round(bxy, 2),
                 ("  %s@f%d ncon=%d ⇒ 跳过放置"
                  % (fmode, f_frame, fdet.get("grip_contacts", -1))) if fmode else ""),
              flush=True)
        recs.append(dict(i=ai, kind=kind, obj=obj, home=home_of.get(obj),
                         pick_ok=bool(gr[0]), dz=round(float(gr[1]), 4),
                         pick_evidence=fdet.get('pick_evidence'),
                         stage_preflight=_stage_evidence if kind == 'stage' else None,
                         obj_end=[round(float(x), 3) for x in ob],
                         base_end=[round(float(x), 3) for x in bxy],
                         d_to_tgt=round(d_tgt, 3), inside=ins,
                         placement_evidence=evidence,
                         inside_margin=ins_diag,
                         slide=round(float(sf), 3) if kind != "stage" else None,
                         fail_mode=fmode, skipped=bool(skipped),
                         fail_frame=f_frame,
                         fail_frame_kind=f_frame_kind,
                         grip_contacts=fdet.get("grip_contacts"),
                         d_obj_eef=fdet.get("d_obj_eef")))
        recs[-1]['operation_outcome'] = operation_outcome(recs[-1])
        if fmode is not None:
            _failed_objs.add(obj)
        if failed_recoveries:
            raise CarryConflict("recovery_exhausted_" + sorted(failed_recoveries)[0])
    tail_hold = getattr(ctrl, "_sticky_body", None)
    if tail_hold is None and _pending_hold is not None:
        tail_hold = _pending_hold + "_main"
    if tail_hold is not None:
        if not recover(tail_hold, _pre_pick.get(tail_hold.removesuffix("_main")),
                       len(home_of), "final_release_held"):
            raise CarryConflict("final_release_unconfirmed_" + tail_hold)


def prepare_episode(ep, plan_item, n_tidy=4,
                    _drawer_rejections=(), *, admission_profile='scripted'):
    """Build and validate a seeded scene for scripted or interactive collection."""
    ep, plan_item = canonical_record(ep), canonical_record(plan_item)
    if admission_profile not in ('scripted', 'interactive'):
        raise ValueError('Unknown scene admission profile')
    if admission_profile == 'interactive' and os.environ.get('PAMM_GRASP_ASSIST') != '0':
        raise ValueError('Interactive admission requires explicitly disabled grasp assistance')
    from pamm.collection_contract import tidy_objects, assert_spawned
    try:
        tidy = tidy_objects(ep, n_tidy)
    except ValueError as exc:
        return None, {"err": "scene_contract_rejected", "detail": str(exc)}
    # Resolve each object's asset and destination instance before creating the scene.
    from pamm.collection_contract import SceneSeeds
    scene_seeds = plan_item["scene_seeds"]
    streams = SceneSeeds(**scene_seeds)
    seed = streams.env_seed
    _obj_assets = plan_item["obj_assets"]
    assets_used = dict(plan_item["asset_groups"], per_object=dict(_obj_assets),
                       asset_source="plan", asset_seed=streams.object_seed)
    spec = {"objects": [dict(name=o["name"], group=o["group"], home=o["home"],
                             fragile=o.get("fragile", False), zone=o["zone"],
                             home_zone=o.get("home_zone", o["zone"]),
                             asset=_obj_assets.get(o["name"]),
                             asset_variant=(plan_item.get("obj_variants") or {}).get(o["name"])) for o in tidy],
            "conflict_cell": ep.get("conflict_cell"),
            "initial_relations": ep.get('initial_relations', []),
            "active_primitives": ep.get("active_primitives", ["F", "C"])}
    spec["scene_seeds"] = dict(scene_seeds)
    spec['_drawer_exclusions'] = [row['selected'] for row in _drawer_rejections]
    load_diagnostics = []
    env = inst(spec, seed, diagnostics=load_diagnostics)
    if env is None:
        return None, {"err": "load_fail", "assets_used": assets_used,
                      "load_diagnostics": load_diagnostics}

    def reject(info):
        env.close()
        return None, info

    try:
        from pamm.asset_variants import actual_variants
        assert_spawned(tidy, env)
        assets_used["variants"] = actual_variants(env)
        if hasattr(env, "source_surface_assignment"):
            assets_used["source_surface_assignment"] = env.source_surface_assignment
        assets_used["scene_seeds"] = dict(scene_seeds)
        assets_used["model_attempt"] = env.model_attempt
        assets_used["layout_id"] = int(env.layout_id)
        assets_used["style_id"] = env.style_id if isinstance(env.style_id, dict) else int(env.style_id)
        fixtures, specs, home_of = {}, [], {}
        for o in tidy:
            hn = o["home"]
            home_of[o["name"]] = hn
            fixtures[hn] = home_fx(env, hn)
            specs.append({"name": o["name"], "group": o["group"], "home": hn,
                          "fragile": o.get("fragile", False), "hazard": o.get("hazard", False),
                          "danger_class": o.get("danger_class")})
        for spec_item in specs:
            from pamm.asset_semantics import annotation
            category = _obj_assets.get(spec_item["name"], "")
            semantic = annotation(category)
            if semantic["group"] != spec_item["group"]:
                raise ValueError("Planned semantic group disagrees with resolved asset")
            spec_item.update(semantic)
        ctrl = ArmController(env)
        ctrl._scene_admission_profile = admission_profile
        ctrl._semantic_specs = {s["name"]: s for s in specs}
        ctrl._target_preference = plan_item["target_preference"]
        ctrl._staged_objects = set()
        _gf = load_grasp_fracs()
        if _gf:
            _tbl = {}
            for o in tidy:
                _a = _obj_assets.get(o["name"]) or PT.GROUP_TO_OBJGROUP.get(o["group"])
                if _a in _gf:
                    _tbl[o["name"] + "_main"] = _gf[_a]
            if _tbl:
                ctrl.grasp_frac = _tbl
                print("  抓取高度(标注 chosen):", _tbl, flush=True)
        pre = preopen_drawers(env, fixtures, ctrl=ctrl)
        if pre:
            print("  preopen:", pre, flush=True)
        if 'drawer' in fixtures:
            from pamm.scene_placement import LayoutSampler
            target = container_place_target(env, fixtures['drawer'])
            stands = LayoutSampler(env, ctrl, tidy).stands(target[:2])
            env.drawer_selection['physical_stand_verified'] = bool(stands)
            assets_used['drawer_selection'] = env.drawer_selection
            assets_used['drawer_selection']['rejected_candidates'] = list(_drawer_rejections)
            if not stands:
                rejected = dict(selected=env.drawer.name, reason='physical_stand_unavailable')
                if len(env.drawer_selection['ranked']) <= 1:
                    return reject(dict(err='no_operable_top_drawer', assets_used=assets_used))
                # Zone assignment depends on the drawer. Rebuild before any
                # recording with the same seeds and the next ranked candidate.
                env.close()
                return prepare_episode(ep, plan_item, n_tidy,
                    _drawer_rejections=(*_drawer_rejections, rejected), admission_profile=admission_profile)
            drawer_items = [o for o in tidy if o['home']=='drawer']
            if drawer_items:
                target, capacity = exposed_place_target(env, ctrl, fixtures['drawer'],
                    drawer_items[0]['name']+'_main', n_slots=len(drawer_items))
                assets_used['drawer_initial_capacity'] = capacity
                if target is None:
                    return reject(dict(err='drawer_group_capacity_unavailable', assets_used=assets_used,
                                       detail=capacity))
        tray_items = [o['name'] for o in tidy if o['home']=='tray']
        if tray_items:
            from pamm.tray_geometry import group_capacity
            fits, capacity = group_capacity(env, tray_items)
            assets_used['tray_initial_capacity'] = capacity
            if not fits:
                return reject(dict(err='tray_group_capacity_unavailable', assets_used=assets_used, detail=capacity))
        from pamm.scene_placement import arrange_reachable_scene
        required_stage = ()
        admitted, admission = arrange_reachable_scene(env, ctrl, tidy, required_stage,
                                                      lambda xy: _which_counter(env, xy))
        if not admitted:
            return reject({"err": "scene_layout_rejected", "detail": admission,
                           "assets_used": assets_used})
        # Apply object and robot perturbations to the admitted layout.
        if streams.object_aug_seed is not None:
            magnitude = {k: float(v) for k, v in (plan_item.get('augmentation_magnitude') or {}).items()
                         if k in ('obj_delta', 'yaw_delta')}
            if not perturb_poses(env, ctrl, [o["name"] for o in tidy],
                                 streams.rng("object_aug_seed"), **magnitude):
                return reject({"err": "aug_perturb_fail", "assets_used": assets_used})
            if check_item_spacing(env, ctrl, tidy):
                return reject({"err": "aug_spacing_fail", "assets_used": assets_used})
            from pamm.scene_placement import LayoutSampler, verify_approach, clear_pick_lane
            from pamm.placement_geometry import object_bounds
            sampler = LayoutSampler(env, ctrl, tidy)
            for obj in tidy:
                body = obj['name']+'_main'
                position = ctrl.obj_pos(body)[:2]
                bounds = object_bounds(env, obj['name'])
                occupied = [object_bounds(env, other) for other in env.objects if other != obj['name']]
                stands = [s for s in sampler.stands(position)
                          if clear_pick_lane(position, s, bounds, occupied)]
                if not stands:
                    return reject({'err': 'aug_unreachable', 'object': obj['name'],
                                   'assets_used': assets_used})
                if admission_profile == 'interactive':
                    from pamm.scene_placement import geometric_admission
                    check = geometric_admission(ctrl, body, stands)
                    if not check['ok']:
                        return reject(dict(err='aug_geometric_route_unavailable',
                            object=obj['name'], details=check, assets_used=assets_used))
                    assets_used.setdefault('augmentation_admission', {})[obj['name']] = check
                    ctrl.spawn_stands[body] = dict(object_xy=position.tolist(),
                        stand=check['stand'], physical_grasp_verified=None,
                        admission_profile='interactive')
                    continue
                attempts = []
                for stand in stands[:3]:
                    check = verify_approach(ctrl, body, stand)
                    attempts.append(dict(stand=stand.tolist(), **check))
                    if check['ok']:
                        break
                if not check['ok']:
                    return reject({'err':'aug_pick_exit_unverified','object':obj['name'],
                                   'details':dict(check, attempts=attempts),'assets_used':assets_used})
                assets_used.setdefault('augmentation_admission', {})[obj['name']] = attempts
                ctrl.spawn_stands[body] = dict(object_xy=ctrl.obj_pos(body)[:2].tolist(),stand=stand.tolist(),
                    held_pick_qpos=check.get('held_pick_qpos'),held_exit_qpos=check.get('held_exit_qpos'),
                    pose_signature=check['pose_signature'])
        if streams.robot_aug_seed is not None:
            from pamm.scene_augmentation import perturb_robot_room, random_spawn
            # Human scenes: uniform start over the reachable floor.
            spawn = random_spawn if admission_profile == 'interactive' else perturb_robot_room
            ok, details = spawn(ctrl, [o["name"] for o in tidy], streams.rng("robot_aug_seed"))
            assets_used["robot_augmentation"] = details
            if not ok:
                return reject({"err": "aug_base_fail", "assets_used": assets_used})
        assets_used["resolved_object_poses"] = {
            o["name"]: dict(position=env.sim.data.body_xpos[
                env.sim.model.body_name2id(o["name"] + "_main")].tolist(),
                quaternion=env.sim.data.body_xquat[
                env.sim.model.body_name2id(o["name"] + "_main")].tolist()) for o in tidy}
        assets_used['admission_profile'] = admission_profile
        if admission_profile == 'interactive':
            assets_used['unassisted_grasp_evidence'] = 'unknown_until_executed'
        from pamm.source_assignment_metadata import record_resolved_assignments
        record_resolved_assignments(env, ctrl, tidy, assets_used, lambda xy: _which_counter(env, xy))
        return dict(env=env, ctrl=ctrl, tidy=tidy, fixtures=fixtures,
                    specs=specs, home_of=home_of, assets_used=assets_used,
                    obj_assets=_obj_assets, obj_variants=assets_used["variants"],
                    scene_spec=spec, scene_seed=seed), {}
    except BaseException:
        env.close()
        raise


def _collect_prepared(ctx, max_steps):
    env, ctrl, tidy = ctx["env"], ctx["ctrl"], ctx["tidy"]
    from pamm.collection_contract import assert_spawned
    assert_spawned(tidy, env)
    fixtures, home_of = ctx["fixtures"], ctx["home_of"]
    assets_used, _obj_assets = ctx["assets_used"], ctx["obj_assets"]
    from pamm.live_planner import LivePlanner
    reader = SimStateReader(env, ctx["specs"], fixtures=fixtures)
    ctrl._live_planner = LivePlanner(ctrl, ctrl._semantic_specs, fixtures,
                                    ctrl._target_preference, reader.component_history,
                                    surface_at=lambda xy: _which_counter(env, xy))
    rec = _Recorder(env, reader, ctrl, fixtures=fixtures)
    ctx['recorder'] = rec
    if max_steps and int(max_steps) > 0:
        _inner_on_step = ctrl.on_step

        def _capped_on_step(action, _f=_inner_on_step, _lim=int(max_steps)):
            _f(action)
            if len(rec.transitions) >= _lim:
                raise StepCap("step_cap_%d" % _lim)
        ctrl.on_step = _capped_on_step
    src_fx = {cfg["name"]: cfg["placement"]["fixture"] for cfg in env.object_cfgs
              if cfg.get("name", "").startswith("o")}

    act_recs = []          # 外部持有 → 中途异常也保留已完成动作的逐动作结果
    # Record the segment identifier alongside each control step.
    segs = []
    from pamm.job_progress import active_progress
    progress = active_progress()
    if progress is not None:
        progress.attach(rec, segs, act_recs)

    def _on_seg(ai, kind, obj, home):
        rec.object_travel.operation(kind, obj)
        if progress is not None:
            progress.segment(kind, obj)
        segs.append(dict(segment_id=len(segs), i=ai, kind=kind, obj=obj, home=home,
                         decision_id=getattr(ctrl, '_active_decision_id', None),
                         t0=len(rec.transitions), quality_review_required=True))
    # Keep the first loss-of-grasp frame for each tracked object.
    drop_frames = {}
    _prev_step = ctrl.on_step

    def _watch_step(action, _f=_prev_step):
        _f(action)
        b = getattr(ctrl, "_watch_body", None)
        if b is None or b in drop_frames or float(action[ctrl.g0]) <= 0.5:
            return
        if not _holding(env, ctrl, b):
            drop_frames[b] = len(rec.transitions)
    ctrl.on_step = _watch_step
    fails = []
    try:
        execute_plan(env, ctrl, home_of, src_fx,
                     on_action=_on_seg, recs_out=act_recs,
                     frame_now=lambda: len(rec.transitions), fail_out=fails,
                     drop_frames=drop_frames)
    except (Exception, StepCap) as ex:
        if isinstance(ex, StepCap):
            print("  [cap] %s ⇒ 达到回合上限" % repr(ex)[:40], flush=True)
        elif isinstance(ex, CarryConflict):
            print("  [carry] %s ⇒ 携物检查中止回合" % repr(ex)[:60], flush=True)
        else:
            import traceback; traceback.print_exc()
        _extra = {}
        try:
            _T = len(rec.transitions)
            for _k, _s in enumerate(segs):
                _s.setdefault("t1", segs[_k + 1]["t0"] if _k + 1 < len(segs) else _T)
                _annotate_recovery_segment(_s, act_recs)
                _s.setdefault("lang", _subtask_lang(_s.get("kind"), _s.get("obj"),
                                                    _s.get("home"),
                                                    next((o["group"] for o in tidy
                                                          if o["name"] == _s.get("obj")), None),
                                                    _obj_assets.get(_s.get("obj"))))
            from pamm.operation_outcomes import annotate_segments
            annotate_segments(segs, act_recs)
            _extra = {
                "per_obj_inside": [home_inside(
                    env, o["name"], home_of[o["name"]],
                    fixtures[home_of[o["name"]]]) for o in tidy],
                "per_obj_nominal": [(home_inside(env, o["name"], home_of[o["name"]], None)
                                     if home_of[o["name"]] in MOVABLE_HOMES else
                                     bool(OU.obj_inside_of(
                                         env, o["name"], fixtures[home_of[o["name"]]])))
                                    for o in tidy],
                "lang_goal": env.get_ep_meta().get("lang", "tidy the counter"),
                "final_obs": getattr(rec, "final_obs", None)}
            print("  [cap] 已完成部分: inside=%s ⇒ 按分档保留"
                  % _extra["per_obj_inside"], flush=True)
        except Exception as ex2:
            print("  [cap] 部分进度判定失败: %s" % repr(ex2)[:60], flush=True)
        return rec.transitions, False, {**_extra,
                                        "err": repr(ex)[:120], "n_tr": len(rec.transitions),
                                        "actions": act_recs, "segments": segs,
                                        "fails": fails, "assets_used": assets_used,
                                        "fail_frame": (int(fails[0]["frame"]) if fails else -1),
                                        "fail_reason": ("%s_%s" % (fails[0]["mode"], fails[0]["obj"])
                                                        if fails else ""),
                                        "n_skipped": len(fails)}

    per = [home_inside(env, o["name"], home_of[o["name"]], fixtures[home_of[o["name"]]])
           for o in tidy]
    per_nom = [(home_inside(env, o["name"], home_of[o["name"]], None)
                if home_of[o["name"]] in MOVABLE_HOMES else
                bool(OU.obj_inside_of(env, o["name"], fixtures[home_of[o["name"]]])))
               for o in tidy]
    success = all(per) and bool(rec.transitions) and rec.transitions[-1]["reward_components"][
        "subcomponents"]["all_stable_home"]

    # Mark terminal success after the final placement settles.
    if success and rec.transitions:
        last = rec.transitions[-1]
        if not rec._terminal_awarded:
            last["terminal_event"] = rec.terminal_bonus
            rec._terminal_awarded = True
        last["done"] = True
    # 闭合段边界(半开区间 [t0,t1), 逐帧展开不重叠不留空) + 并入逐动作成败 + 生成子任务语言
    T = len(rec.transitions)
    group_of = {o["name"]: o["group"] for o in tidy}
    _fail_seg = min((int(f["i"]) for f in fails), default=None)
    for k, s in enumerate(segs):
        s["t1"] = segs[k + 1]["t0"] if k + 1 < len(segs) else T
        r = next((x for x in act_recs if x.get("i") == s["i"]), None)
        if r is not None:
            s["pick_ok"], s["inside"] = r.get("pick_ok"), r.get("inside")
            s["d_to_tgt"] = r.get("d_to_tgt")
            s["fail_mode"] = r.get("fail_mode")
            s["skipped"] = bool(r.get("skipped"))
            _annotate_recovery_segment(s, act_recs)
            from pamm.operation_outcomes import operation_outcome
            _completed = operation_outcome(r, s) == 'success'
            if _fail_seg is not None and int(s["i"]) > _fail_seg and _completed:
                s["completed_after_failure"] = True
        s["lang"] = _subtask_lang(s["kind"], s["obj"], s["home"], group_of.get(s["obj"]),
                                  _obj_assets.get(s["obj"]))
    from pamm.operation_outcomes import annotate_segments
    annotate_segments(segs, act_recs)
    try:
        lang_goal = env.get_ep_meta().get("lang", "tidy the counter")
    except Exception:
        lang_goal = "tidy the counter"
    return rec.transitions, success, {"per_obj_inside": per, "per_obj_nominal": per_nom,
                                      "n_tr": len(rec.transitions), "actions": act_recs,
                                      "segments": segs, "lang_goal": lang_goal,
                                      "final_obs": rec.final_obs,
                                      "fails": fails, "assets_used": assets_used,
                                      "fail_frame": (int(fails[0]["frame"]) if fails else -1),
                                      "fail_reason": ("%s_%s" % (fails[0]["mode"], fails[0]["obj"])
                                                      if fails else ""),
                                      "n_skipped": len(fails)}


