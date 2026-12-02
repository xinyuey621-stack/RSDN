"""Nonblocking ownership locks that are safe on shared cache filesystems."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import socket
import time
import uuid


@contextmanager
def file_lock(path, purpose):
    """Acquire exclusively, fail immediately if occupied, release on exceptions.

    Existing locks are never removed automatically: the recorded PID may refer
    to a different host or PID namespace. After a killed process, an operator
    must inspect the recorded host/PID before removing its lock.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    owner = dict(schema=1, host=socket.gethostname(), pid=os.getpid(),
                 token=uuid.uuid4().hex, purpose=purpose, created_unix=time.time())
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        try:
            existing = json.loads(path.read_text())
            identity = 'host=%s pid=%s' % (existing.get('host', 'unknown'), existing.get('pid', 'unknown'))
        except (OSError, ValueError, AttributeError):
            identity = 'unknown/legacy owner'
        raise RuntimeError('Cache/data preparation lock exists at %s (%s). '
                           'Run one prepare process first, then launch seeds sharing the completed cache. '
                           'No wait or automatic lock removal was attempted; inspect the owner host/PID '
                           'before manually removing a stale lock.' % (path, identity)) from exc
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump(owner, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    try:
        yield owner
    finally:
        # Do not remove a replacement lock if an operator changed it meanwhile.
        try:
            current = json.loads(path.read_text())
            if isinstance(current, dict) and current.get('token') == owner['token']:
                path.unlink()
        except (OSError, ValueError):
            pass
