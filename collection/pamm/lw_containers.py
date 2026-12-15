"""Register Lightwheel movable containers and check object placement inside them."""
import os

import numpy as np

LW_CONTAINER_SPECS = {
    "tray":          dict(scale=1.0,  washable=True),
    "fruit_bowl":    dict(scale=1.0,  washable=True),
    "dish_rack":     dict(scale=1.0,  washable=True),
    "tiered_basket": dict(scale=0.85, washable=True),
}


def register(only=None, verbose=True):
    """Register the selected installed container categories in the Lightwheel registry."""
    import robocasa
    import robocasa.models.objects.kitchen_objects as KO
    from robocasa.models.objects.kitchen_object_utils import ObjCat

    base = os.path.join(os.path.dirname(robocasa.__file__),
                        "models", "assets", "objects")
    # Use the registered basket as the template for Lightwheel types.
    proto = KO.OBJ_CATEGORIES["basket"]["lightwheel"]
    added, skipped = [], []
    for name, kw in LW_CONTAINER_SPECS.items():
        if only is not None and name not in only:
            continue
        folder = os.path.join(base, "lightwheel", name)
        if not os.path.isdir(folder):
            skipped.append((name, "磁盘上没有 lightwheel/%s 目录" % name))
            continue
        d = KO.OBJ_CATEGORIES.setdefault(name, {})
        if "lightwheel" in d:
            skipped.append((name, "已登记, 跳过"))
            continue
        d["lightwheel"] = ObjCat(
            name=name, types=proto.types,
            model_folders=["lightwheel/%s" % name],
            graspable=False, washable=bool(kw["washable"]),
            scale=float(kw["scale"]), reg_type="lightwheel")
        n = len(getattr(d["lightwheel"], "mjcf_paths", []) or [])
        added.append((name, n))
    if verbose:
        for name, n in added:
            print("  [登记] %-14s lightwheel 变体 %d 个" % (name, n), flush=True)
        for name, why in skipped:
            print("  [跳过] %-14s %s" % (name, why), flush=True)
    return added


def container_tilt_deg(env, recep_name):
    """容器自身竖轴与世界竖直的夹角(度)。自由体容器被撞翻后此值远大于 30。"""
    m, d = env.sim.model, env.sim.data
    bid = int(m.body_name2id(recep_name + "_main"))
    R = np.asarray(d.body_xmat[bid], float).reshape(3, 3)
    up = R[:, 2]
    c = float(np.clip(up[2] / (float(np.linalg.norm(up)) + 1e-9), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def obj_in_movable_container(env, obj_name, recep_name, max_tilt_deg=30.0):
    """Return the containment result and measurements for contact, horizontal distance and
    container tilt.
    """
    if recep_name == "c_tray":
        from pamm.tray_geometry import tray_status
        return tray_status(env, obj_name, recep_name)
    from robocasa.utils.object_utils import check_obj_in_receptacle
    tilt = container_tilt_deg(env, recep_name)
    raw = bool(check_obj_in_receptacle(env, obj_name, recep_name))
    return (raw and tilt <= max_tilt_deg), {"raw_inside": raw,
                                            "tilt_deg": round(tilt, 2)}


def _selftest(cat="tray", item="reamer", seed=0):
    os.environ.setdefault("MUJOCO_GL", "egl")
    import pamm.envs.preference_tidy as PT
    from robocasa.utils.env_utils import create_env

    print("=" * 68)
    print("lightwheel 容器登记自检: 容器=%s 测试物=%s seed=%d" % (cat, item, seed))
    print("=" * 68, flush=True)
    register(only=[cat])

    PT.GROUP_TO_OBJGROUP["utensil"] = item
    PT.GROUP_TO_OBJGROUP["drink"] = cat
    PT.PreferenceTidy.set_episode_spec({
        "objects": [
            {"name": "o0", "group": "utensil", "home": "counter",
             "fragile": False, "zone": 0},
            {"name": "recep", "group": "drink", "home": "counter",
             "fragile": False, "zone": 0},
        ],
        "conflict_cell": None, "active_primitives": ["F", "C"]})
    try:
        env = create_env(env_name="PreferenceTidy", robots="PandaOmron",
                         seed=seed, obj_registries=["lightwheel"])
        env.reset()
    except Exception as ex:
        print("✗ create_env 失败:", repr(ex)[:180], flush=True)
        return False

    m, d = env.sim.model, env.sim.data

    def bpos(nm):
        return np.asarray(d.body_xpos[int(m.body_name2id(nm))], float).copy()

    rp0 = bpos("recep_main")
    hr = float(getattr(env.objects["recep"], "horizontal_radius", -1.0))
    print("容器初始位置 %s | horizontal_radius=%.4f ⇒ inside 水平阈值 0.7*hr=%.4f m"
          % (np.round(rp0, 3), hr, 0.7 * hr), flush=True)

    # Drop the test object 12 cm above the container.
    bid = int(m.body_name2id("o0_main"))
    qa = int(m.jnt_qposadr[int(m.body_jntadr[bid])])
    d.qpos[qa:qa + 3] = [rp0[0], rp0[1], rp0[2] + 0.12]
    d.qpos[qa + 3:qa + 7] = [1.0, 0.0, 0.0, 0.0]
    d.qvel[:] = 0.0
    env.sim.forward()
    try:
        act = np.zeros(env.action_dim)
    except Exception:
        act = np.zeros(env.action_spec[0].shape)
    for _ in range(200):
        env.step(act)

    ok, dg = obj_in_movable_container(env, "o0", "recep")
    op1 = bpos("o0_main")
    rp1 = bpos("recep_main")
    print("沉降 200 步后: 物体 %s | 容器移位 %.3f m | 容器倾角 %.1f 度"
          % (np.round(op1, 3), float(np.linalg.norm(rp1[:2] - rp0[:2])),
             dg["tilt_deg"]), flush=True)
    print("归位判定: 严格(含倾倒守卫)=%s | 库原判据=%s"
          % (ok, dg["raw_inside"]), flush=True)
    print("LW CONTAINER SELFTEST DONE", flush=True)
    env.close()
    return True


if __name__ == "__main__":
    import sys

    _cat = sys.argv[1] if len(sys.argv) > 1 else "tray"
    _item = sys.argv[2] if len(sys.argv) > 2 else "reamer"
    sys.exit(0 if _selftest(_cat, _item) else 1)