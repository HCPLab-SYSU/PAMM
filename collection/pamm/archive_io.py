"""Read a single NPY row from NPZ without allocating its entire Unicode array."""
from pathlib import Path
import zipfile
import numpy as np


def array_info(path, key):
    """Read shape/order/dtype without decompressing the array payload."""
    with zipfile.ZipFile(path) as archive, archive.open(key+'.npy') as stream:
        version = np.lib.format.read_magic(stream)
        reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                  else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = reader(stream)
        return dict(shape=shape, fortran_order=fortran, dtype=dtype)


def write_from_chunks(destination, chunks, arrays, progress=None):
    """Finalize an ordinary NPZ without building full Unicode/image columns.

    Consecutive checkpoints duplicate exactly one replay boundary. All other
    rows are copied once. Unequal Unicode widths are promoted without truncation.
    The caller owns the temporary destination and atomic final rename.
    """
    if not chunks:
        raise ValueError('Cannot finalize an empty checkpoint sequence')
    frame = 0
    for chunk in chunks:
        if chunk['start'] != frame or chunk['stop'] <= frame:
            raise ValueError('Checkpoint frames are not consecutive')
        frame = chunk['stop']
    keys = ('state','action','next_state','image','wrist_image','priv','collide','collide_mm',
            'replay_states','replay_controller','replay_actions',
            'replay_step_states','replay_step_controller')
    with zipfile.ZipFile(chunks[0]['path']) as first:
        available = set(first.namelist())
    keys = [key for key in keys if key+'.npy' in available]
    if set(keys) & set(arrays):
        raise ValueError('Duplicate streamed and in-memory columns')
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,allowZip64=True) as output:
        for key in keys:
            infos = [array_info(chunk['path'],key) for chunk in chunks]
            boundary = key in ('replay_states','replay_controller')
            trailing = infos[0]['shape'][1:]
            for chunk, info in zip(chunks,infos):
                if (info['fortran_order'] or info['dtype'].hasobject or
                    info['shape'] != (chunk['stop']-chunk['start']+int(boundary),)+trailing):
                    raise ValueError('Incompatible checkpoint column: '+key)
            dtype = np.result_type(*[info['dtype'] for info in infos])
            with output.open(key+'.npy','w',force_zip64=True) as stream:
                np.lib.format.write_array_header_2_0(stream,dict(
                    descr=np.lib.format.dtype_to_descr(dtype),fortran_order=False,
                    shape=(frame+int(boundary),)+trailing))
                for index, chunk in enumerate(chunks):
                    for row in array_rows(chunk['path'],key,start=int(boundary and index > 0)):
                        stream.write(np.asarray(row,dtype=dtype).tobytes(order='C'))
                        if progress is not None:
                            progress.work('save_rows')
        for key, value in arrays.items():
            with output.open(key+'.npy','w',force_zip64=True) as stream:
                np.lib.format.write_array(stream,np.asarray(value),allow_pickle=False)


def array_row(path, key, index):
    return next(array_rows(path, key, start=index, count=1))


def array_rows(path, key, start=0, count=None):
    """Stream rows from a replay column, reconstructing deduplicated step boundaries as needed."""
    if key in ('replay_step_states', 'replay_step_controller'):
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
        if key + '.npy' not in names and 'replay_step_dedup.npy' in names:
            yield from _deduplicated_step_rows(path, key, start, count)
            return
    yield from _array_rows(path, key, start, count)


def _deduplicated_step_rows(path, key, start, count):
    base = 'replay_states' if key == 'replay_step_states' else 'replay_controller'
    total = array_info(path, base)['shape'][0] - 1
    start = start + total if start < 0 else start
    count = total - start if count is None else count
    overrides = {}
    with np.load(path, allow_pickle=False) as archive:
        if key + '_sparse.npy' in archive.zip.namelist():
            index, rows = archive[key + '_rows'], archive[key + '_sparse']
            overrides = {int(i): r for i, r in zip(index, rows)}
    for offset, row in enumerate(_array_rows(path, base, start, count)):
        yield overrides.get(start + offset, row)


def _array_rows(path, key, start=0, count=None):
    with zipfile.ZipFile(path) as archive, archive.open(key+'.npy') as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version in ((2, 0), (3, 0)):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError('Unsupported NPY version')
        if fortran or dtype.hasobject or not shape:
            raise ValueError('Row access requires a C-order, nonobject array')
        start = start+shape[0] if start < 0 else start
        count = shape[0]-start if count is None else count
        if not 0 <= start <= shape[0] or count < 0 or start+count > shape[0]:
            raise IndexError((start,count))
        row_bytes = int(np.prod(shape[1:], dtype=np.int64))*dtype.itemsize
        remaining = start*row_bytes
        while remaining:
            block = stream.read(min(remaining, 1024*1024))
            if not block:
                raise ValueError('Truncated array')
            remaining -= len(block)
        for _ in range(count):
            raw = stream.read(row_bytes)
            if len(raw) != row_bytes:
                raise ValueError('Truncated array row')
            yield np.frombuffer(raw,dtype=dtype).copy().reshape(shape[1:])


def load_checkpoint(job, index=-1):
    job = Path(job)
    path = job/'final_checkpoint.npz'
    if index == -1 and path.exists():
        with np.load(path,allow_pickle=False) as archive:
            return dict(state=archive['state'],state_spec=int(archive['state_spec']),
                        controller=bytes(archive['controller_utf8']).decode('utf-8'))
    path = job/'trajectory.npz'
    if not path.exists():
        import json
        metadata = json.loads((job/'partial_checkpoint.json').read_text())
        count = metadata['frames']
        index = count+1+index if index < 0 else index
        chunk = next((c for c in metadata['chunks'] if c['start'] <= index <= c['stop']),None)
        if chunk is None:
            raise IndexError(index)
        path = job/chunk['path']
        index -= chunk['start']
    with np.load(path,allow_pickle=False) as archive:
        spec = int(archive['replay_state_spec'])
    return dict(state=array_row(path,'replay_states',index),state_spec=spec,
                controller=str(array_row(path,'replay_controller',index)))


def save_checkpoint(job, checkpoint):
    import os
    path = Path(job)/'final_checkpoint.npz'
    temporary = path.with_suffix('.tmp')
    with temporary.open('xb') as stream:
        np.savez_compressed(stream,state=checkpoint['state'],state_spec=np.array(checkpoint['state_spec']),
            controller_utf8=np.frombuffer(checkpoint['controller'].encode('utf-8'),dtype=np.uint8))
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return path
