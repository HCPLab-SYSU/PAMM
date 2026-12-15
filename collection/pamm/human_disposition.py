"""Session-wide exclusion, separate from immutable branch exports."""
import json
from pathlib import Path


def excluded(metadata):
    source = metadata.get('human_source', {})
    if metadata.get('status') == 'abandoned' or source.get('abandoned') is True:
        return True
    path = source.get('disposition_path')
    if path:
        try:
            row = json.loads(Path(path).read_text())
            return row.get('session_id') != source.get('session_id') or row.get('abandoned') is not False
        except (OSError, ValueError):
            return True
    return False
