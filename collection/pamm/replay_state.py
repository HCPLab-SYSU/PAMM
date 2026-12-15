"""Full MuJoCo integration checkpoints plus explicit controller/attachment state."""
import hashlib
import json
import tempfile
import base64
import zlib
import os
from pathlib import Path
import numpy as np
from .sim_state import _plain


def native_replay_actions(actions, metadata):
    """Use the native controller precision recorded at collection time."""
    dtype = metadata.get('control_action_dtype')
    if dtype is not None and dtype not in ('float32','float64'):
        raise ValueError('Unsupported native control action dtype: '+str(dtype))
    return np.asarray(actions,dtype=dtype)


def recorded_environment(metadata):
    """Rebuild the scene using the recorded assets and drawer selection."""
    from unittest.mock import patch
    from pamm.scene_setup import inst
    request, assets = metadata['request'], metadata['info']['assets_used']
    objects = [dict(obj, asset=assets['per_object'][obj['name']],
                    asset_variant=assets['variants'][obj['name']])
               for obj in request['episode']['objects']]
    settings = dict(PAMM_ASSET_POLICY='unfiltered')
    if assets['variants'].get('c_tray'):
        settings['PAMM_TRAY_VARIANT'] = assets['variants']['c_tray']
    drawer = assets.get('drawer_selection', {}).get('selected')
    with patch.dict(os.environ, settings):
        return inst(dict(objects=objects, scene_seeds=request['seeds'], _replay_drawer=drawer),
                    request['seeds']['env_seed'])


def plain(value):
    if isinstance(value, np.ndarray):
        return {"array": value.tolist(), "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    return value


def controller_checkpoint(ctrl):
    from .grasp_constraint import checkpoint as attachment_checkpoint
    excluded = ("env", "on_step", "_navigation_records", *getattr(ctrl, '_checkpoint_exclude', ()))
    attrs = {k: plain(v) for k, v in vars(ctrl).items()
             if k not in excluded and _plain(v)}
    # Sets are used for semantic history, and must be explicit in JSON.
    attrs["_staged_objects"] = sorted(getattr(ctrl, "_staged_objects", set()))
    parts = {}
    for i, robot in enumerate(ctrl.env.robots):
        for name, part in robot.part_controllers.items():
            parts[f"{i}:{name}"] = {k: plain(v) for k, v in vars(part).items() if _plain(v)}
    return json.dumps(dict(arm=attrs, parts=parts, attachment=attachment_checkpoint(ctrl.env.sim),
                          grippers={f"{i}:{name}": plain(grip.current_action)
                                    for i, robot in enumerate(ctrl.env.robots) for name, grip in robot.gripper.items()},
                          clocks={k: plain(getattr(ctrl.env, k)) for k in ("timestep", "cur_time", "done")
                                  if hasattr(ctrl.env, k)}), allow_nan=True)


def unpack(value):
    if isinstance(value, dict):
        if set(value) == {"array", "dtype"}:
            return np.asarray(value["array"], dtype=value["dtype"])
        if set(value) == {"bytes_hex"}:
            return bytes.fromhex(value["bytes_hex"])
        return {k: unpack(v) for k, v in value.items()}
    if isinstance(value, list):
        return [unpack(v) for v in value]
    return value


def restore_controller(ctrl, checkpoint, strict=True):
    state = unpack(json.loads(checkpoint["controller"]))
    from .grasp_constraint import restore as restore_attachment
    restore_attachment(ctrl.env.sim, state.get('attachment'))
    missing = [key for key in ("grippers", "clocks") if key not in state]
    if strict and missing:
        raise ValueError("Incomplete controller replay checkpoint: " + ",".join(missing))
    arm = state["arm"]
    arm["_staged_objects"] = set(arm["_staged_objects"])
    vars(ctrl).update(arm)
    for key, attrs in state["parts"].items():
        index, name = key.split(":", 1)
        vars(ctrl.env.robots[int(index)].part_controllers[name]).update(attrs)
    for key, action in state.get("grippers", {}).items():
        index, name = key.split(":", 1)
        ctrl.env.robots[int(index)].gripper[name].current_action = action
    for key, value in state.get("clocks", {}).items():
        setattr(ctrl.env, key, value)
    return missing


def snapshot(ctrl):
    import mujoco
    m, d = ctrl.env.sim.model._model, ctrl.env.sim.data._data
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(m, spec), dtype=np.float64)
    mujoco.mj_getState(m, d, state, spec)
    return {"state": state, "controller": controller_checkpoint(ctrl), "state_spec": int(spec)}


def model_source_xml(env):
    """Return the XML for the active compiled model."""
    source = getattr(env, '_mm_loaded_model_source', None)
    if source is not None and source[0] is env.sim.model:
        return source[1]
    return env.model.get_xml()


def restore_model(env, manifest, base_dir=None):
    """Load the checksum-verified model and bind its XML to this exact instance."""
    from unittest.mock import patch
    from robosuite.utils.binding_utils import MjSim
    xml = manifest['xml']
    if hashlib.sha256(xml.encode()).hexdigest() != manifest['xml_sha256']:
        raise ValueError('Replay XML checksum mismatch')
    native = load_native_model(manifest, base_dir)
    with patch.object(MjSim, 'from_xml_string', return_value=MjSim(native)):
        env.reset_from_xml_string(xml)
    env._mm_loaded_model_source = (env.sim.model, xml)
    env._mm_admission_model_identity = None
    remember_manifest(manifest)
    return native


def adopt_recorded_colors(env, manifest):
    """Restore recorded geom colours and verify the compiled model hash."""
    import mujoco
    import xml.etree.ElementTree as ET
    if manifest.get('mujoco_version') != mujoco.__version__ or not manifest.get('binary_sha256'):
        return False
    try:
        root = ET.fromstring(manifest['xml'])
    except (ET.ParseError, KeyError, TypeError):
        return False
    model = env.sim.model._model
    original = model.geom_rgba.copy()
    for geom in root.iter('geom'):
        name, rgba = geom.get('name'), geom.get('rgba')
        if not name or not rgba:
            continue
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        try:
            values = [float(v) for v in rgba.split()]
        except ValueError:
            continue
        if index >= 0 and len(values) == 4:
            model.geom_rgba[index] = values
    if hashlib.sha256(_saved_binary(model)).hexdigest() != manifest['binary_sha256']:
        model.geom_rgba[:] = original
        return False
    env._mm_loaded_model_source = (env.sim.model, manifest['xml'])
    env._mm_admission_model_identity = None
    remember_manifest(manifest)
    return True


def _saved_binary(model):
    import mujoco
    # mj_saveLastXML is process-global and can refer to another compiled model.
    # MJB captures this model, including runtime cameras, meshes and textures.
    with tempfile.TemporaryDirectory(prefix="mm-replay-model-") as directory:
        path = Path(directory) / "model.mjb"
        mujoco.mj_saveModel(model, str(path))
        return path.read_bytes()


# Manifests a worker already holds, by (binary, XML) identity. Compressing a
# ~500 MB kitchen binary takes seconds; a worker builds or restores few models.
_MANIFESTS = {}


def remember_manifest(manifest):
    if 'binary_zlib_base64' not in manifest:
        return
    while len(_MANIFESTS) >= 2:
        _MANIFESTS.pop(next(iter(_MANIFESTS)))
    _MANIFESTS[manifest['binary_sha256'], manifest['xml_sha256']] = manifest


def model_manifest(env):
    import mujoco
    binary = _saved_binary(env.sim.model._model)
    xml = model_source_xml(env)
    binary_sha256, xml_sha256 = hashlib.sha256(binary).hexdigest(), hashlib.sha256(xml.encode()).hexdigest()
    known = _MANIFESTS.get((binary_sha256, xml_sha256))
    if known is not None:
        return dict(known)
    # Level 1: about 3x faster than the default level and only ~7% larger.
    manifest = dict(xml=xml, xml_sha256=xml_sha256,
                    schema="mm-replay/2", state="mjSTATE_INTEGRATION",
                    model_source="compiled_runtime", mujoco_version=mujoco.__version__,
                    binary_sha256=binary_sha256,
                    binary_zlib_base64=base64.b64encode(zlib.compress(binary, 1)).decode("ascii"))
    remember_manifest(manifest)
    return dict(manifest)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def externalize_model(manifest, job):
    """Store identical compiled models once beside sibling job directories."""
    if "binary_zlib_base64" not in manifest:
        return dict(manifest)
    compressed = base64.b64decode(manifest["binary_zlib_base64"], validate=True)
    digest = hashlib.sha256(compressed).hexdigest()
    directory = Path(job).parent / "replay_models"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (digest+".mjb.zlib")
    if not path.exists():
        with tempfile.TemporaryDirectory(prefix=".model-", dir=directory) as temp:
            temporary = Path(temp) / "model"
            with temporary.open("xb") as stream:
                stream.write(compressed)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass
    if file_sha256(path) != digest:
        raise ValueError("Existing shared replay model has incorrect contents")
    result = {k: v for k, v in manifest.items() if k != "binary_zlib_base64"}
    result.update(schema="mm-replay/3", binary_artifact=dict(
        relative_path="../replay_models/"+path.name, sha256=digest, bytes=len(compressed)))
    return result


def model_binary(manifest, base_dir=None):
    if "binary_artifact" in manifest:
        artifact = manifest["binary_artifact"]
        digest = artifact["sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid replay artifact hash")
        expected = "../replay_models/"+digest+".mjb.zlib"
        if base_dir is None or artifact["relative_path"] != expected:
            raise ValueError("Replay artifact requires its job directory and canonical path")
        compressed = (Path(base_dir)/expected).read_bytes()
        if len(compressed) != artifact["bytes"] or hashlib.sha256(compressed).hexdigest() != digest:
            raise ValueError("Replay artifact checksum mismatch")
    else:
        compressed = base64.b64decode(manifest["binary_zlib_base64"], validate=True)
    binary = zlib.decompress(compressed)
    if hashlib.sha256(binary).hexdigest() != manifest["binary_sha256"]:
        raise ValueError("Replay model checksum mismatch")
    return binary


def load_native_model(manifest, base_dir=None):
    import mujoco
    if "binary_zlib_base64" not in manifest and "binary_artifact" not in manifest:
        return mujoco.MjModel.from_xml_string(manifest["xml"])
    if manifest["mujoco_version"] != mujoco.__version__:
        raise ValueError("Binary replay requires the recorded MuJoCo version")
    binary = model_binary(manifest, base_dir)
    with tempfile.TemporaryDirectory(prefix="mm-replay-load-") as directory:
        path = Path(directory) / "model.mjb"
        path.write_bytes(binary)
        return mujoco.MjModel.from_binary_path(str(path))


def restore_physics(env, checkpoint):
    import mujoco
    from .grasp_constraint import restore as restore_attachment
    if 'controller' in checkpoint:
        restore_attachment(env.sim, json.loads(checkpoint['controller']).get('attachment'))
    mujoco.mj_setState(env.sim.model._model, env.sim.data._data,
                      checkpoint["state"], checkpoint["state_spec"])
    env.sim.forward()
    # Forward refreshes derived geometry but also modifies solver warm starts.
    # Restore integration fields again without another forward pass.
    mujoco.mj_setState(env.sim.model._model, env.sim.data._data,
                      checkpoint["state"], checkpoint["state_spec"])
