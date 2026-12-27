"""Common Foundry pool v2 framing and server message validation."""
import json
import struct
import time
from settings import NETWORK, FINGERPRINT, unique

MAX_FRAME = 16384

def fields(obj, names):
    if not isinstance(obj, dict) or set(obj) != set(names.split()):
        raise ValueError("Unexpected protocol fields")

def invalid_number(_):
    raise ValueError("Expected JSON integer")

def parse(data):
    msg = json.loads(data.decode("utf-8"), object_pairs_hook=unique,
                     parse_float=invalid_number, parse_constant=invalid_number)
    if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
        raise ValueError("Expected typed JSON object")
    if msg["type"] == "error":
        raise RuntimeError("Pool error")
    return msg

def exact(conn, count, deadline):
    buf = bytearray()
    while len(buf) < count:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Frame timeout")
        conn.settimeout(remaining)
        data = conn.recv(count - len(buf))
        if not data:
            raise ConnectionError("Server closed connection")
        buf.extend(data)
    return bytes(buf)

def receive(conn):
    deadline = time.monotonic() + 4
    try:
        count = struct.unpack(">I", exact(conn, 4, deadline))[0]
        if not 1 <= count <= MAX_FRAME:
            raise ValueError("Frame size")
        return parse(exact(conn, count, deadline))
    finally:
        conn.settimeout(4)

def send(conn, obj):
    data = json.dumps(obj, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()
    if not 1 <= len(data) <= MAX_FRAME:
        raise ValueError("Frame size")
    conn.sendall(struct.pack(">I", len(data)) + data)

def octets(value):
    if not isinstance(value, list) or len(value) != 32 or any(type(x) is not int or not 0 <= x < 256 for x in value):
        raise ValueError("Expected 32 octets")
    return bytes(value)

def expect_identity(msg, typ):
    suffix = {"auth_challenge":"nonce", "hello_ack":"session_id accounting_semantics persistence"}
    fields(msg, "type protocol_version network_id consensus_fingerprint " + suffix[typ])
    if (msg["type"] != typ or type(msg["protocol_version"]) is not int or msg["protocol_version"] != 2 or
            octets(msg["network_id"]) != NETWORK or octets(msg["consensus_fingerprint"]) != FINGERPRINT):
        raise ValueError("Unexpected protocol or mainnet identity")
    if typ == "auth_challenge":
        octets(msg["nonce"])
    elif not all(isinstance(msg[k], str) for k in ("accounting_semantics","persistence")):
        raise ValueError("Invalid accounting fields")
