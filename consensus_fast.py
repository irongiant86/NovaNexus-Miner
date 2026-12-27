import struct,json
from pathlib import Path
from blake3 import blake3
from settings import PS,MODEL,raw_vectors
P=2130706433
def derive(part,data):
    return blake3(data,derive_key_context="CommonFoundry/ForgeMatrix/V4/"+part+"/v1").digest()
def b32(x):
    v=bytes.fromhex(x)
    if len(v)!=32:raise ValueError("32 bytes vereist")
    return v
def challenge(v):
    return derive("Challenge",struct.pack("<I",1)+b32(v["network_id"])+b32(v["previous_block"])+b32(v["transaction_root"])+struct.pack("<QQ",v["height"],v["timestamp"])+b32(v["target"])+struct.pack("<II",4,1)+PS+MODEL+struct.pack("<Q",int(v["nonce"])))
import ctypes
_native=ctypes.CDLL(str(Path(__file__).parent/"build/validate-native.so"))
_valid=_native.cmfd_valid_u32le
_valid.argtypes=(ctypes.c_char_p,ctypes.c_size_t)
_valid.restype=ctypes.c_int
def final(ch,data):
    if len(data)!=524288*4 or not _valid(data,len(data)):
        raise ValueError("Ongeldige final activation")
    return derive("FinalActivation",ch+struct.pack("<Q",524288)+data)
def work(ch,fa):
    return derive("Work",struct.pack("<III",1,4,1)+PS+MODEL+ch+fa)
def vectors():
    raw=raw_vectors
    if b32(raw["model_manifest_digest"])!=MODEL:raise ValueError("Manifest mismatch")
    vs=[dict(x) for x in raw["vectors"]]
    for changed in raw["changed_vectors"]:
        v=dict(next(x for x in vs if x["height"]==changed["height"] and "change" not in x))
        if changed["change"]=="nonce+1":v["nonce"]=str(int(v["nonce"])+1)
        elif changed["change"]=="timestamp+1":v["timestamp"]+=1
        else:raise ValueError("Onbekende vectorwijziging")
        v.update(changed)
        vs.append(v)
    if len(vs)!=8:raise ValueError("Expected eight vectors")
    for v in vs:
        ch=challenge(v)
        if ch!=b32(v["challenge_digest"]):raise ValueError("Challenge mismatch")
        if work(ch,b32(v["final_activation_digest"]))!=b32(v["work_digest"]):raise ValueError("Work binding mismatch")
    return vs
def coefficients(ch,layer):
    h=blake3(ch+struct.pack("<I",layer),derive_key_context="CMFD/FORGEMATRIX/MASKCOEFF/V2")
    n=64
    while True:
        c=bytes(x for x in h.digest(length=n) if x<=250)[:20]
        if len(c)==20:return c
        n*=2
