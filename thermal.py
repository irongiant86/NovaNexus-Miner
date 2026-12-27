"""Supervised NVMe SMART watchdog. Fail closed on missing or malformed data."""
import json
from pathlib import Path
import re
import subprocess
import sys
import time

def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate SMART field")
    return result

def check(device, limit):
    if not re.fullmatch(r"/dev/nvme[0-9]+",device):
        raise ValueError("Invalid NVMe controller")
    d = json.loads(subprocess.check_output(
        ["/usr/sbin/nvme","smart-log",device,"-o","json"],timeout=5,
        stderr=subprocess.DEVNULL),object_pairs_hook=unique)
    values = [d[key] for key in ("temperature_sensor_1","temperature","critical_warning","media_errors")]
    if any(type(n) is not int for n in values):
        raise ValueError("Invalid SMART data")
    k, composite, warning, errors = values
    if not 230 < k < limit or not 230 < composite < 353 or warning or errors:
        raise RuntimeError("Unsafe NVMe")
    return k

def main(args):
    once = args == ["--cool"]
    try:
        if args and not once:
            raise ValueError("Unknown arguments")
        device = Path("/etc/nn-miner/device").read_text().strip()
        sample = 0
        while True:
            k = check(device,353 if once else 357)
            if sample%10 == 0 or k>=353:
                print(f"SSD WATCHDOG {k-273.15:.1f} C",flush=True)
            if once:
                return
            sample += 1
            time.sleep(3)
    except Exception:
        print("SSD WATCHDOG STOP",flush=True)
        if not once:
            subprocess.run(["/usr/bin/systemctl","--no-block","stop","nn-miner.service"],timeout=5)
        sys.exit(1)

if __name__ == "__main__":
    main(sys.argv[1:])
