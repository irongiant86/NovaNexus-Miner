"""Read operator inputs once, before importing the controller."""
import hashlib
import ipaddress
import json
import os
import re
import stat
from pathlib import Path
import pins

def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON field")
    return result

def digest(value):
    if not isinstance(value, str) or not re.fullmatch('[a-fA-F0-9]{64}', value):
        raise ValueError("Expected 32 bytes as hex")
    return bytes.fromhex(value)

def validate(data):
    fields = {"payout","worker","pool_host","pool_port","certificate_sha256",
              "parameter_set","model","scratch"}
    if not isinstance(data, dict) or set(data) != fields:
        raise ValueError("Configuration fields")
    digest(data["parameter_set"])
    payout = digest(data["payout"])
    if len(set(payout)) < 2:
        raise ValueError("Placeholder payout")
    # BIP340 lift_x existence check only. No signing material is needed.
    x = int.from_bytes(payout, "big")
    p = 2**256 - 2**32 - 977
    if x >= p or pow((x**3 + 7) % p, (p-1)//2, p) != 1:
        raise ValueError("Invalid x-only secp256k1 payout")
    if len(set(digest(data["certificate_sha256"]))) < 2:
        raise ValueError("Placeholder pin")
    if type(data["pool_port"]) is not int or not 1 <= data["pool_port"] <= 65535:
        raise ValueError("Port")
    host = data["pool_host"]
    if not isinstance(host, str) or "%" in host:
        raise ValueError("Expected numeric pool address")
    address = ipaddress.ip_address(host)
    if address.is_multicast or address.is_unspecified or address.is_loopback or address.is_link_local:
        raise ValueError("Pool address")
    if not isinstance(data["worker"], str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,32}",data["worker"]) or data["worker"]=="CHOOSE_A_WORKER_LABEL":
        raise ValueError("Worker label")
    if data["model"] == data["scratch"]:
        raise ValueError("Separate scratch and model required")
    for field in ("model","scratch"):
        if not isinstance(data[field], str) or any(ord(c)<32 for c in data[field]) or ".." in Path(data[field]).parts:
            raise ValueError("Unsafe path")
        if not Path(data[field]).is_absolute():
            raise ValueError("Absolute paths required")

def configure(path):
    if not path.is_absolute():
        raise ValueError("Absolute configuration path required")
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) != 0o600 or st.st_nlink != 1 or st.st_size > 16384:
        raise ValueError("Use a private configuration file owned by the miner account")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        if os.fstat(stream.fileno()) != st:
            raise ValueError("Configuration changed")
        contents = stream.read(16385)
    if len(contents) != st.st_size:
        raise ValueError("Configuration size changed")
    data = json.loads(contents.decode("utf-8"), object_pairs_hook=unique)
    validate(data)
    load_inputs(data)

def load_inputs(data):
    global cfg, HOST, PORT, PIN, NETWORK, FINGERPRINT, PS, MODEL, raw_vectors
    vector_path = Path(__file__).resolve().parent / "data/vectors.json"
    if not stat.S_ISREG(vector_path.lstat().st_mode) or vector_path.stat().st_size > 65536:
        raise ValueError("Vector file")
    payload = vector_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != pins.VECTORS:
        raise ValueError("Vector file digest")
    raw = json.loads(payload, object_pairs_hook=unique)
    model = digest(raw["model_manifest_digest"])
    network = digest(raw["vectors"][0]["network_id"])
    ps = digest(data["parameter_set"])
    fingerprint = digest(pins.CONSENSUS_FINGERPRINT)
    if network.hex() != pins.NETWORK_ID or model.hex() != pins.MODEL_MANIFEST_DIGEST:
        raise ValueError("Network or model")
    if hashlib.sha256(ps+model+network+fingerprint).hexdigest() != pins.IDENTITY:
        raise ValueError("Protocol identity")
    if any(digest(v["network_id"]) != network for v in raw["vectors"]):
        raise ValueError("Vector network")
    cfg, raw_vectors = data, raw
    HOST, PORT, PIN = data["pool_host"], data["pool_port"], data["certificate_sha256"].lower()
    PS, MODEL, NETWORK, FINGERPRINT = ps, model, network, fingerprint
