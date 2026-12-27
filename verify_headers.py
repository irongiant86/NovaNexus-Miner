"""Verify the complete include tree from CUTLASS v3.8.0, offline."""
import hashlib
import sys
from pathlib import Path

def tree(path):
    if path.is_symlink():
        raise ValueError("Symlink in include tree")
    if path.is_file():
        blob = path.read_bytes()
        return hashlib.sha1(b"blob %d\0" % len(blob) + blob).digest()
    if not path.is_dir():
        raise ValueError("Unexpected file type")
    body = bytearray()
    for entry in sorted(path.iterdir(), key=lambda p: p.name.encode() + (b"/" if p.is_dir() else b"")):
        mode = b"40000" if entry.is_dir() else b"100755" if entry.stat().st_mode & 0o100 else b"100644"
        body.extend(mode + b" " + entry.name.encode() + b"\0" + tree(entry))
    return hashlib.sha1(b"tree %d\0" % len(body) + body).digest()

if __name__ == "__main__":
    if tree(Path(sys.argv[1])).hex() != "b0ca3e8cc21bc768163445c3713dffad06362a40":
        sys.exit("Unexpected CUTLASS headers")
    print("CUTLASS include tree matches v3.8.0")
