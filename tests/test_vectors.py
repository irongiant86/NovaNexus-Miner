"""Offline byte-layout checks. Optional real BLAKE3 binding test with a private config."""
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pins
import settings

def expected(raw):
    base = {item["height"]:item for item in raw["vectors"]}
    assert list(base)==[4082,17855,17856,17857,17858,17859]
    rows=list(base.values())
    for delta, height, field in zip(raw["changed_vectors"],(17859,17858),("nonce","timestamp"),strict=True):
        assert delta["height"]==height and delta["change"]==field+"+1"
        value=int(base[height][field])+1
        rows.append(base[height]|delta|{field:str(value) if field=="nonce" else value})
    for i,row in enumerate(rows):
        assert row["network_id"]==pins.NETWORK_ID
        assert (bytes.fromhex(row["work_digest"])<=bytes.fromhex(row["target"]))==(i<6)
    return rows

def layout(rows,raw):
    # Independent serialization oracle, with synthetic PS. No cryptographic claim.
    ps=bytes(range(32))
    model=bytes.fromhex(raw["model_manifest_digest"])
    def le(x,size=8):return int(x).to_bytes(size,"little")
    def lookup(row,key):return settings.digest(row[key])
    prefix=le(1,4)
    suffix=le(4,4)+le(1,4)+ps+model
    table={}
    for row in rows:
        block=b"".join(lookup(row,k) for k in ("network_id","previous_block","transaction_root"))
        block+=le(row["height"])+le(row["timestamp"])+lookup(row,"target")
        ch=lookup(row,"challenge_digest")
        table["Challenge",prefix+block+suffix+le(row["nonce"])]=ch
        table["Work",prefix+suffix+ch+lookup(row,"final_activation_digest")]=lookup(row,"work_digest")
    assert len(table)==16
    settings.PS,settings.MODEL,settings.raw_vectors=ps,model,raw
    with patch.dict(sys.modules,{"blake3":Mock()}),patch("ctypes.CDLL",return_value=Mock()):
        import consensus_fast as cf
        with patch.object(cf,"derive",side_effect=lambda kind,b:table[kind,b]) as derive:
            assert cf.vectors()==rows and derive.call_count==16
            for key in ("challenge_digest","work_digest"):
                with patch.dict(raw["changed_vectors"][1],{key:bytes(32).hex()}):
                    try:cf.vectors()
                    except ValueError:pass
                    else:raise AssertionError("Corruption accepted")
        with patch.object(cf,"_valid",return_value=0):
            for size in (0,2097151,2097152,2097153):
                try:cf.final(bytes(32),bytes(size))
                except ValueError:pass
                else:raise AssertionError("Invalid activation accepted")
        with patch.object(cf,"_valid",return_value=1),patch.object(cf,"derive") as d:
            cf.final(ch,bytes(2097152))
            d.assert_called_once_with("FinalActivation",ch+le(524288)+bytes(2097152))
    print("PASS 8 vector expansions, targets and preimage layouts (synthetic parameter, mocked hashes and native validator)")

def main():
    if not __debug__ or not sys.flags.isolated or len(sys.argv)>2:
        raise SystemExit("Use python3 -I -B tests/test_vectors.py [absolute-config-path]")
    payload=(ROOT/"data/vectors.json").read_bytes()
    assert hashlib.sha256(payload).hexdigest()==pins.VECTORS
    raw=json.loads(payload,object_pairs_hook=settings.unique)
    assert raw["model_manifest_digest"]==pins.MODEL_MANIFEST_DIGEST
    meta=json.loads((ROOT/"data/model.json").read_bytes(),object_pairs_hook=settings.unique)
    bank=meta["model"]
    assert meta["release"]=="v0.1.0-rc.1" and bank["sha256"]==pins.BANK
    assert [p["name"] for p in bank["parts"]]==[f"V4-MODEL-V2.bank.part{i:02}" for i in range(1,5)]
    assert all(p["bytes"]==1610743854 and len(settings.digest(p["sha256"]))==32 for p in bank["parts"])
    assert sum(p["bytes"] for p in bank["parts"])==bank["bytes"]==184+524288+384*4096**2
    rows=expected(raw)
    if len(sys.argv)==1:
        layout(rows,raw)
        return
    settings.configure(Path(sys.argv[1]))
    with patch("ctypes.CDLL",return_value=Mock()):
        import controller
        assert controller.vectors()==rows
        assert controller.origin(bytes(range(161,193)),7)==14717289378212294996
    print("PASS 8 real challenge/work bindings and nonce origin. No final activations computed.")

if __name__=="__main__":
    try:main()
    except Exception as exc:sys.exit("STOP ("+type(exc).__name__+")")
