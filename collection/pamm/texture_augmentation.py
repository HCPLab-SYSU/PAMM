"""Two visual siblings per reviewed trajectory; physics and quotas are shared."""
import hashlib
import re
from pathlib import Path
import numpy as np

SCHEMA = 'mm-texture-augmentation/1'
COPIES = 2


def material_group(name):
    if name.startswith(('robot', 'mobilebase', 'gripper')) or re.match(r'^(o\d+_|c_)', name):
        return None
    if 'backing' in name or 'handle' in name or 'transparent' in name:
        return None
    if 'floor' in name:
        return 'floor'
    if 'wall' in name:
        return 'wall'
    if 'counter_top' in name:
        return 'counter'
    if any(k in name for k in ('counter_base', 'housing', 'stack', 'cab', 'shelves', 'bottom')):
        return 'cabinet'
    return None


def texture_indices(initial_state_id, count=100):
    if not initial_state_id or count < COPIES:
        raise ValueError('An actual shared initial identity and at least two textures are required')
    seed = int.from_bytes(hashlib.sha256((SCHEMA+':'+initial_state_id).encode()).digest()[:8], 'big')
    return [int(i) for i in np.random.default_rng(seed).choice(count, COPIES, replace=False)]


def non_texture_digest(model):
    """All exposed numerical model arrays except texture pixels, before/after."""
    h = hashlib.sha256()
    for name in sorted(dir(model)):
        if name in ('tex_rgb', 'tex_data') or name.startswith('_'):
            continue
        value = getattr(model, name)
        if isinstance(value, np.ndarray):
            h.update(name.encode()); h.update(str(value.shape).encode());h.update(str(value.dtype).encode())
            h.update(value.tobytes())
    return h.hexdigest()


def apply_textures(model, index):
    """Change only already-allocated texture bytes, before renderer creation.

    Do not call XML style replacement: that can rebuild furniture and topology.
    A texture shared with protected objects/robot materials is left unchanged.
    """
    import mujoco
    from PIL import Image
    from robocasa.utils import texture_swap as library
    from .replay_state import file_sha256
    if not 0 <= index < 100:
        raise ValueError('Texture catalog index must be in [0,100)')
    catalog = dict(cabinet=library.CABINET_TEX_NAMES, counter=library.COUNTER_TOP_TEX_NAMES,
                   floor=library.FLOOR_TEX_NAMES, wall=library.WALL_TEX_NAMES)
    paths = {g:Path(library.TEXTURES_DIR)/g/names[index] for g,names in catalog.items()}
    before = non_texture_digest(model)
    users = {}
    for mid in range(model.nmat):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, mid) or ''
        group = material_group(name)
        for tid in np.asarray(model.mat_texid[mid]).reshape(-1):
            if tid >= 0:
                users.setdefault(int(tid), []).append((name,group))
    # A generic material name is insufficient to protect object appearance:
    # explicitly audit every referencing geom as well.
    protected = set()
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,gid) or ''
        if name.startswith(('robot','mobilebase','gripper')) or re.match(r'^(o\d+_|c_)',name):
            mid=int(model.geom_matid[gid])
            if mid >= 0:
                protected.update(int(t) for t in np.asarray(model.mat_texid[mid]).reshape(-1) if t >= 0)
    pixels = model.tex_rgb if hasattr(model,'tex_rgb') else model.tex_data
    channels = getattr(model,'tex_nchannel',None)
    changed=[];skipped=[]
    for tid, refs in sorted(users.items()):
        groups={g for _,g in refs}
        if tid in protected or None in groups or len(groups)!=1:
            skipped.append(dict(texture_id=tid,materials=refs,reason='shared_or_unclassified'));continue
        group=next(iter(groups));path=paths[group]
        width,height=int(model.tex_width[tid]),int(model.tex_height[tid])
        nch=int(channels[tid]) if channels is not None else 3
        if nch != 3:raise ValueError('Expected RGB texture storage')
        bitmap=Image.open(path).convert('RGB')
        if min(bitmap.size)<32:raise ValueError('Placeholder-sized texture: '+str(path))
        # Cube textures have six square faces stacked vertically.
        cube=int(model.tex_type[tid])==int(mujoco.mjtTexture.mjTEXTURE_CUBE)
        if cube and height==6*width:
            a=np.tile(np.asarray(bitmap.resize((width,width),Image.Resampling.LANCZOS)),(6,1,1))
        else:a=np.asarray(bitmap.resize((width,height),Image.Resampling.LANCZOS))
        start=int(model.tex_adr[tid]);end=start+width*height*3
        original=hashlib.sha256(pixels[start:end].tobytes()).hexdigest()
        pixels[start:end]=a.reshape(-1)
        changed.append(dict(texture_id=tid,group=group,source=str(path),source_sha256=file_sha256(path),
            before_sha256=original,after_sha256=hashlib.sha256(a.tobytes()).hexdigest(),materials=[n for n,_ in refs]))
    if not changed or before!=non_texture_digest(model):
        raise ValueError('No eligible texture or non-texture model changed')
    return dict(schema=SCHEMA,catalog_index=index,changed=changed,skipped=skipped,
                non_texture_model_sha256=before,physics_unchanged=True)


def validate_review(metadata, review):
    from .collection_contract import manifest_digest
    from .quality_tiers import tiers
    if review.get('job_id')!=metadata['job_id'] or review.get('source_manifest_sha256')!=manifest_digest(metadata):
        raise ValueError('Texture review must bind the exact source manifest')
    if metadata.get('success') is not True or any(
            review.get(key) != metadata.get(key) for key in ('success', 'room_identity')):
        raise ValueError('Texture review cannot change physical success or room identity')
    if not tiers(review)['main']:
        raise ValueError('Only reviewed main-tier trajectories get production texture siblings')
    if not review.get('calibration_sha256') or not review.get('quality_reviewer'):
        raise ValueError('Texture siblings require posterior calibration and quality review evidence')
    return review


def sibling_sources(source, root, review):
    """Fail closed if one of the required visual siblings is missing/stale."""
    import json
    from .replay_state import file_sha256
    from .collection_contract import manifest_digest
    from .archive_io import array_info
    meta=json.loads((source/'manifest.json').read_text());validate_review(meta,review)
    directory=Path(root)/meta['job_id'];complete=json.loads((directory/'COMPLETE.json').read_text())
    digest=file_sha256(source/'trajectory.npz')
    if (complete.get('schema') != SCHEMA or complete.get('parent_job_id') != meta['job_id'] or
        complete.get('diagnostic') is not False or complete.get('copies')!=2 or complete.get('source_trajectory_sha256')!=digest or
        digest != meta['artifacts']['trajectory']['sha256']):
        raise ValueError('Texture set is diagnostic, incomplete or mismatched')
    result=[]
    if [r.get('directory') for r in complete['variants']]!=['texture_1','texture_2']:
        raise ValueError('Texture set must contain exactly two ordered siblings')
    for number,row in enumerate(complete['variants'],1):
        folder=directory/row['directory'];manifest=folder/'manifest.json'
        if file_sha256(manifest)!=row['manifest_sha256']:raise ValueError('Texture manifest corrupt')
        data=json.loads(manifest.read_text())
        if (data.get('schema') != SCHEMA or data.get('status') != 'complete' or data.get('variant') != number or
            data.get('physics_steps') != 0 or data.get('independent_trial') is not False or
            data.get('texture', {}).get('physics_unchanged') is not True or
            data.get('diagnostic') is not False or data.get('frames')!=meta['frames'] or
            data.get('parent_job_id')!=meta['job_id'] or data.get('source_trajectory_sha256')!=digest or
            data.get('source_manifest_sha256')!=manifest_digest(meta) or
            data.get('review_sha256')!=manifest_digest(review) or data.get('inherits_label')!=review['posterior']):
            raise ValueError('Texture source, review or label mismatch')
        images=folder/'images.npz'
        if file_sha256(images)!=data['images_sha256']:raise ValueError('Texture RGB corrupt')
        for key in ('image','wrist_image'):
            info=array_info(images,key)
            if info['shape']!=(meta['frames']+1,224,224,3) or info['dtype']!=np.uint8:
                raise ValueError('Texture RGB shape/dtype mismatch')
        result.append((number,images))
    return result
