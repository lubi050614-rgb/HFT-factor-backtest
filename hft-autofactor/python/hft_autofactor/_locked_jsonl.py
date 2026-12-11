"""Cross-process transactions on append-only JSONL files."""
import json
import os
from contextlib import contextmanager

if os.name == "nt":
    import msvcrt
else:
    import fcntl


@contextmanager
def locked_file(path, *, read_only=False):
    with path.open("rb" if read_only else "a+b") as fh:
        fh.seek(0)
        if os.name == "nt":
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
        else:
            fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.seek(0)
            yield fh
        finally:
            if os.name == "nt":
                # A buffered seek after a short-circuited scan can stay inside
                # the read buffer. _locking uses the underlying CRT offset.
                fh.seek(0, os.SEEK_END)
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fh, fcntl.LOCK_UN)


def entries(fh):
    """Yield one dict per nonblank line, or None for an unreadable entry."""
    for line in fh:
        if line.strip():
            try:
                entry = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                entry = None
            yield entry if isinstance(entry, dict) else None


def append_entry(fh, entry):
    data = json.dumps(entry, ensure_ascii=False, default=str).encode("utf-8")
    if fh.seek(0, os.SEEK_END):
        fh.seek(-1, os.SEEK_END)
        if fh.read(1) != b"\n":
            data = b"\n" + data
    fh.seek(0, os.SEEK_END)
    fh.write(data + b"\n")
    fh.flush()
    os.fsync(fh.fileno())
