"""Tournament-specific PGA upload persistence using the unified app store."""
from io import BytesIO
import hashlib
import json
from ai2_local_storage import save_file, load_file

def event_key(tournament, course, start_date, slot, recovery_code):
    if not str(tournament).strip() or not str(course).strip() or len(str(recovery_code)) < 24:
        return None
    identity = [str(tournament).strip().casefold(), str(course).strip().casefold(),
                str(start_date), str(recovery_code)]
    digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    return "Tournament uploads/" + digest + "/" + slot

def save_event_upload(data_dir, kind, filename, payload):
    if not kind:
        return
    previous = load_file(data_dir, "PGA", kind)
    if previous is None or previous[:2] != (filename, payload):
        save_file(data_dir, "PGA", kind, filename, payload)

def restore_event_upload(data_dir, kind):
    previous = load_file(data_dir, "PGA", kind) if kind else None
    if previous is None:
        return None
    result = BytesIO(previous[1])
    result.name = previous[0]
    return result
