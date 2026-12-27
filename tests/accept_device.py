"""Operator-only offline acceptance on an isolated spare. See ACCEPTANCE.md."""
import argparse
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import launch
import settings

def exercise(c, worker, rows, record):
    worker.parity()
    worker.health()
    record("startup",Path("final.bin").read_bytes())
    # Each GO4 still consumes the full eight-slot coefficient file.
    for index,(width,start,cancel) in enumerate(((4,17,False),(8,2**64-4,False),
                                                 (8,103,True),(8,103,False),(4,65537,False))):
        worker.health()
        _,chs,coeff=c.prepare_cpu(rows[index],start)
        c.write_coeff(chs,coeff)
        output=Path("final.bin")
        output.unlink(missing_ok=True)
        worker.app.stdin.write(f"GO{width}\n")
        worker.app.stdin.flush()
        if cancel:
            time.sleep(.1)
            flag=Path("cancel.job")
            flag.touch(exist_ok=False)
            try:
                worker.wait("BATCH_CANCELLED",20)
                if output.exists() or Path("final.tmp").exists():
                    raise RuntimeError("Cancelled output")
            finally:
                flag.unlink()
            continue
        worker.wait("BATCH_READY",20)
        payload=output.read_bytes()
        if len(payload)!=width*2097152:
            raise RuntimeError("Activation length")
        for slot in range(width):
            c.final(chs[slot],payload[slot*2097152:(slot+1)*2097152])
        record(f"case{index}",payload)
    worker.health()

def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase",choices=("record","compare"))
    parser.add_argument("config",type=Path)
    args=parser.parse_args()
    if not sys.flags.isolated or not __debug__:
        raise RuntimeError("Isolated Python required")
    os.umask(0o077)
    settings.configure(args.config)
    scratch=Path(settings.cfg["scratch"])
    model=Path(settings.cfg["model"])
    launch.guards(scratch)
    import controller as c
    rows=c.vectors()
    stamp=launch.verify_model(model)
    golden=scratch/"acceptance-cta"
    if args.phase=="record":
        golden.mkdir(mode=0o700)
    elif golden.is_symlink() or not (golden/"complete").is_file():
        raise RuntimeError("Missing complete reference")
    def record(name,payload):
        target=golden/name
        if args.phase=="record":
            with target.open("xb") as f:
                f.write(payload)
        elif target.is_symlink() or target.stat().st_size!=len(payload) or target.read_bytes()!=payload:
            raise RuntimeError("Activation mismatch")
        print(args.phase,name,len(payload),flush=True)
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        previous=Path.cwd()
        try:
            os.chdir(work)
            c.write_coeff([c.challenge(row) for row in rows])
            Path("bank").touch(exist_ok=False)
            launch.guards(scratch)
            st=model.stat()
            if stamp!=str((st.st_ino,st.st_size,st.st_mtime_ns)):
                raise RuntimeError("Changed model")
            worker=c.Worker(str(model),str(Path(work)/"bank"))
            try:
                exercise(c,worker,rows,record)
            finally:
                worker.close()
            if worker.app.returncode!=0:
                raise RuntimeError("Worker exit")
        finally:
            os.chdir(previous)
    if args.phase=="record":
        (golden/"complete").touch(exist_ok=False)
    print("OFFLINE ACCEPTANCE SEQUENCE COMPLETE",flush=True)

if __name__=="__main__":
    try:main()
    except Exception as exc:sys.exit("STOP ("+type(exc).__name__+")")
