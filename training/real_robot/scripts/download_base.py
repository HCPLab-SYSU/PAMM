import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.parse
import urllib.request

import google_crc32c


ROOT = Path(os.environ.get('REAL_ROBOT_PI05_ROOT', Path(__file__).resolve().parents[1]))
DESTINATION = ROOT / 'weights/pi05_base'
PREFIX = 'checkpoints/pi05_base/params/'


def fetch_part(item, begin, end, destination):
    if destination.exists() and destination.stat().st_size == end-begin+1:
        return
    url = 'https://openpi-assets.storage.googleapis.com/' + item['name'] + '?generation=' + item['generation']
    temporary = destination.with_suffix('.partial')
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers={'Range': f'bytes={begin}-{end}'})
            with urllib.request.urlopen(request, timeout=90) as response, temporary.open('wb') as stream:
                if response.status != 206 or response.headers.get('Content-Range') != f'bytes {begin}-{end}/{item["size"]}':
                    raise RuntimeError(f'Unexpected range response: {response.status} {response.headers}')
                while chunk := response.read(4*1024**2):
                    stream.write(chunk)
            if temporary.stat().st_size != end-begin+1:
                raise RuntimeError('Incomplete range')
            temporary.replace(destination)
            return
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2*(attempt+1))


def verify(path, item):
    checksum = google_crc32c.Checksum()
    sha256 = hashlib.sha256()
    md5 = hashlib.md5()
    with path.open('rb') as stream:
        while chunk := stream.read(8*1024**2):
            checksum.update(chunk)
            sha256.update(chunk)
            md5.update(chunk)
    assert path.stat().st_size == int(item['size'])
    assert base64.b64encode(checksum.digest()).decode() == item['crc32c'], str(path)
    if 'md5Hash' in item:
        assert base64.b64encode(md5.digest()).decode() == item['md5Hash'], str(path)
    return dict(bytes=path.stat().st_size, sha256=sha256.hexdigest(), crc32c=item['crc32c'], generation=item['generation'])


def main():
    DESTINATION.mkdir(parents=True, exist_ok=True)
    manifest_path = DESTINATION / 'official-manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        query = urllib.parse.urlencode({'prefix': PREFIX, 'fields': 'items(name,size,md5Hash,crc32c,generation),nextPageToken'})
        manifest = json.load(urllib.request.urlopen('https://storage.googleapis.com/storage/v1/b/openpi-assets/o?'+query, timeout=60))
        assert 'nextPageToken' not in manifest and manifest['items']
        manifest_path.write_text(json.dumps(manifest, indent=2))
    jobs, parts = [], {}
    total = sum(int(item['size']) for item in manifest['items'])
    print(json.dumps(dict(stage='manifest', files=len(manifest['items']), bytes=total)), flush=True)
    for item in manifest['items']:
        relative = item['name'][len(PREFIX):]
        target = DESTINATION / 'params' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            verify(target, item)
            continue
        part_root = DESTINATION / 'parts' / hashlib.sha256(item['name'].encode()).hexdigest()
        part_root.mkdir(parents=True, exist_ok=True)
        parts[item['name']] = []
        for begin in range(0, int(item['size']), 4*1024**2):
            end = min(begin+4*1024**2, int(item['size']))-1
            part = part_root / str(begin)
            parts[item['name']].append(part)
            jobs.append((item, begin, end, part))
    started = time.monotonic()
    completed_bytes = 0
    workers = int(os.environ.get('PI05_DOWNLOAD_WORKERS', '64'))
    print(json.dumps(dict(stage='concurrency', workers=workers)), flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_part, *job): job for job in jobs}
        for future in as_completed(futures):
            future.result()
            item, begin, end, part = futures[future]
            completed_bytes += end-begin+1
            print(json.dumps(dict(stage='download', completed_bytes=completed_bytes, total_bytes=total, seconds=time.monotonic()-started)), flush=True)
    verified = {}
    for item in manifest['items']:
        relative = item['name'][len(PREFIX):]
        target = DESTINATION / 'params' / relative
        if not target.exists():
            temporary = target.with_suffix('.assembling')
            with temporary.open('wb') as stream:
                for part in parts[item['name']]:
                    with part.open('rb') as source:
                        while chunk := source.read(8*1024**2):
                            stream.write(chunk)
            verify(temporary, item)
            temporary.replace(target)
        verified[relative] = verify(target, item)
        for part in parts.get(item['name'], []):
            part.unlink()
    (DESTINATION / 'verified.json').write_text(json.dumps(dict(source='gs://openpi-assets/checkpoints/pi05_base/params', files=verified, bytes=total), indent=2))
    print('VERIFIED_NATIVE_PI05', flush=True)


if __name__ == '__main__':
    main()
