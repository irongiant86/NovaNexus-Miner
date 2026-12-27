"""Isolated entry point. GPU modes require the guarded system service."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import re
import stat
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import pins
import settings

def verify_model(path):
    from blake3 import blake3
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_size != 184+524288+384*4096**2:
        raise ValueError("Model type or size")
    stamp = str((before.st_ino,before.st_size,before.st_mtime_ns))
    with path.open("rb") as f:
        header = f.read(184)
        manifest = blake3(header,derive_key_context="CMFD/FORGEMATRIX/V2/MANIFEST")
        if len(header)!=184 or manifest.digest()!=settings.MODEL:
            raise ValueError("Manifest")
        full, payload = hashlib.sha256(header), blake3()
        while chunk := f.read(1048576):
            full.update(chunk)
            payload.update(chunk)
        if header[56:88].hex()!=pins.PAYLOAD_ROOT or payload.digest()!=header[56:88] or full.hexdigest()!=pins.BANK:
            raise ValueError("Model integrity")
        after = os.fstat(f.fileno())
        if before.st_dev != after.st_dev or stamp != str((after.st_ino,after.st_size,after.st_mtime_ns)):
            raise ValueError("Model changed")
    return stamp

def guards(scratch):
    if os.getuid()==0 or platform.machine()!="aarch64":
        raise RuntimeError("Requires unprivileged ARM64 service")
    group = Path("/sys/fs/cgroup/system.slice/nn-miner.service")
    if "0::/system.slice/nn-miner.service" not in Path("/proc/self/cgroup").read_text().splitlines():
        raise RuntimeError("Run via the guarded unit")
    if int((group/"memory.max").read_text()) > 5*1024**3 or int((group/"memory.swap.max").read_text()) != 0:
        raise RuntimeError("Memory limits")
    if subprocess.run(["/usr/bin/systemctl","is-active","--quiet","nn-thermal.service"],timeout=5).returncode != 0:
        raise RuntimeError("Watchdog down")
    st = scratch.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) != 0o700:
        raise ValueError("Private scratch directory required")
    dev = st.st_dev
    sysdev = Path(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}").resolve(strict=True)
    controller = Path("/etc/nn-miner/device").read_text().strip()
    if not re.fullmatch(r"/dev/nvme[0-9]+",controller) or Path(controller).name not in sysdev.parts:
        raise RuntimeError("Scratch outside monitored NVMe")
    fs = os.statvfs(scratch)
    if fs.f_bavail*fs.f_frsize < 7*1024**3:
        raise RuntimeError("Scratch space")

def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("mode",choices=("check","parity","mine"))
    parser.add_argument("config",type=Path)
    args = parser.parse_args()
    if not sys.flags.isolated or not __debug__:
        raise RuntimeError("Use python3 -I without optimization")
    os.umask(0o077)
    settings.configure(args.config)
    cfg = settings.cfg
    scratch, model = Path(cfg["scratch"]), Path(cfg["model"])
    if args.mode != "check":
        guards(scratch)
    import controller
    vs = controller.vectors()
    if controller.origin(bytes(range(0xa1,0xc1)),7)!=14717289378212294996:
        raise ValueError("Nonce origin")
    stamp = verify_model(model)
    print("Model, nonce origin and eight challenge/work bindings verified",flush=True)
    if args.mode == "check":
        return
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        previous = Path.cwd()
        try:
            os.chdir(work)
            controller.write_coeff([controller.challenge(v) for v in vs])
            fd = os.open("bank",os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
            os.close(fd)
            guards(scratch)
            controller.main(str(model), stamp, str(Path(work)/"bank"),
                            settings.digest(cfg["payout"]), args.mode=="parity")
        finally:
            os.chdir(previous)

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        # Never echo config or pool-controlled exception text.
        sys.exit("STOP (" + type(exc).__name__ + ")")
