import os,time,struct,queue,threading,subprocess as sp,re,ssl,socket,hashlib,hmac
from pathlib import Path
from collections import OrderedDict
from blake3 import blake3
from consensus_fast import vectors,challenge,final,work,b32,coefficients
from pool_protocol import MAX_FRAME,receive,send,expect_identity,fields,parse
from settings import cfg,HOST,PORT,PIN,NETWORK,FINGERPRINT

class Fault(RuntimeError): pass
MASK=(1<<64)-1
def u64(v):
    if type(v) is not int or not 0<=v<=MASK:raise Fault("Ongeldig u64-veld")
    return v
def bytes32(v):
    if not isinstance(v,list) or len(v)!=32 or any(type(x) is not int or not 0<=x<256 for x in v):
        raise Fault("Ongeldige 32-byte reeks")
    return bytes(v)
def origin(jobid,session):
    h=blake3(jobid+struct.pack("<Q",session),derive_key_context="CMFD/DEVNET-POOL/NONCE-ORIGIN/V1")
    return int.from_bytes(h.digest()[:8],"little")
def decode_job(msg):
    fields(msg, "type job")
    if msg["type"]!="job":raise Fault("Expected job")
    raw=msg["job"]
    fields(raw, "challenge job_id share_target")
    b=raw["challenge"]
    fields(b, "network_id previous_block transaction_root target height timestamp")
    c={k:bytes32(b[k]).hex() for k in ("network_id","previous_block","transaction_root","target")}
    c.update({k:u64(b[k]) for k in ("height","timestamp")})
    st=bytes32(raw["share_target"])
    if bytes.fromhex(c["network_id"])!=NETWORK or st<bytes.fromhex(c["target"]):
        raise Fault("Foute mainnetjob")
    return bytes32(raw["job_id"]),c,st

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

def coeff_data(chs):
    if len(chs)!=8:raise Fault("Batch verwacht acht nonces")
    # Eight slots per layer for GO8.
    data=bytearray()
    for l in range(385):
        for ch in chs:data.extend(coefficients(ch,(l-1)&0xffffffff))
    if len(data)!=385*8*20:raise Fault("Coeff lengte fout")
    return bytes(data)

def write_coeff(chs,prepared=None):
    data=coeff_data(chs) if prepared is None else prepared
    if len(data)!=385*8*20:raise Fault("Coeff lengte fout")
    Path("coeff.new").write_bytes(data)
    os.replace("coeff.new","coeff")

def prepare_cpu(b,start):
    nonces=[(start+i)&MASK for i in range(8)]
    chs=[challenge(b|{"nonce":nonce}) for nonce in nonces]
    return nonces,chs,coeff_data(chs)

def validate_cpu(chs,data):
    if len(data)!=8*2097152:raise Fault("Onvolledige batch")
    return [work(c,final(c,data[j*2097152:(j+1)*2097152])) for j,c in enumerate(chs)]

class CPUPipeline:
    def __init__(self):
        self.prep=ThreadPoolExecutor(max_workers=1)
        self.valid=ThreadPoolExecutor(max_workers=1)
        self.prepared=None
        self.pending=None
        self.hits=0;self.misses=0;self.validated=0

    def prepare(self,k,b,start):
        old=self.prepared
        self.prepared=None
        if old is not None and old[:2]==(k,start):
            try:result=old[2].result(timeout=2)
            except FutureTimeout as e:raise Fault("CPU prep timeout") from e
            self.hits+=1
        else:
            if old is not None:old[2].cancel()
            result=prepare_cpu(b,start)
            self.misses+=1
        nxt=(start+8)&MASK
        self.prepared=(k,nxt,self.prep.submit(prepare_cpu,dict(b),nxt))
        return result

    def queue_validation(self,jid,session,nonces,st,chs,data):
        if self.pending is not None:raise Fault("CPU pipeline backlog")
        self.pending=(jid,session,tuple(nonces),st,
                      self.valid.submit(validate_cpu,tuple(chs),data))

    def finish(self,pool,wait=False):
        if self.pending is None:return 0
        jid,session,nonces,st,f=self.pending
        if not wait and not f.done():return 0
        try:digests=f.result(timeout=2)
        except FutureTimeout as e:raise Fault("CPU validatie timeout") from e
        pool.drain()
        self.validated+=8
        if pool.session!=session or pool.job[0]!=jid:
            self.pending=None
            return 8
        for nonce,digest in zip(nonces,digests):
            pool.submit(jid,nonce,digest,st)
        self.pending=None
        return 0

    def discard(self):
        if self.prepared is not None:self.prepared[2].cancel()
        self.prepared=None
        lost=8 if self.pending is not None else 0
        if self.pending is not None:self.pending[4].cancel()
        self.pending=None
        return lost

    def close(self):
        self.discard()
        self.prep.shutdown(wait=True,cancel_futures=True)
        self.valid.shutdown(wait=True,cancel_futures=True)

class Worker:
    def __init__(self, bank, tmp):
        self.sensor=sp.Popen(['/usr/bin/stdbuf','-oL','tegrastats','--interval','1000'],stdout=sp.PIPE,text=True)
        self.app=None
        self.q=queue.Queue()
        self.sensor_fault=None
        self.last_sensor=time.monotonic()
        self.temp=None; self.watts=None
        try:
            self.start(bank,tmp)
        except BaseException:
            self.close()
            raise
    def start(self,bank,tmp):
        self.sensor_thread=threading.Thread(target=self.monitor,daemon=True); self.sensor_thread.start()
        while self.temp is None:
            self.check_sensor()
            time.sleep(.05)
        self.check_sensor()
        self.app=sp.Popen([str(Path(__file__).parent/'build/worker'),tmp,bank],stdin=sp.PIPE,stdout=sp.PIPE,stderr=sp.STDOUT,text=True,bufsize=1)
        self.reader=threading.Thread(target=self.read,daemon=True);self.reader.start()
    def monitor(self):
        try:
            for line in self.sensor.stdout:
                temps=[float(v) for v in re.findall(r'(?:gpu|cpu|tj)@([0-9.]+)C',line)]
                if not temps or max(temps)>=82:raise Fault("Temperatuurgrens/sensorfout")
                self.temp=max(temps);p=re.search(r'VDD_IN\s+(\d+)mW',line)
                if p:self.watts=int(p[1])/1000
                self.last_sensor=time.monotonic()
            raise Fault("tegrastats gestopt")
        except Exception as e:self.sensor_fault=e
    def check_sensor(self):
        if self.sensor_fault or time.monotonic()-self.last_sensor>8:
            raise Fault("Sensor/temperatuurfout: "+str(self.sensor_fault))
    def health(self):
        self.check_sensor()
        if self.app.poll() is not None:raise Fault(f"CUDA-worker afgesloten {self.app.returncode}")
    def read(self):
        for line in self.app.stdout:
            line=line.rstrip()
            if line in ("PARITY_READY","BATCH_READY","BATCH_CANCELLED"):self.q.put(line)
            elif "passes/s" not in line:print(line,flush=True)
        self.q.put("EOF")
    def wait(self,marker,timeout):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            self.health()
            try:x=self.q.get(timeout=.25)
            except queue.Empty:continue
            if x!=marker:raise Fault("Onverwachte workerstatus "+x)
            return
        raise Fault("GPU timeout "+marker)
    def parity(self):
        self.wait("PARITY_READY",300)
        data=Path("final.bin").read_bytes()
        if len(data)!=8*2097152:raise Fault("Onvolledige parity-uitvoer")
        for j,v in enumerate(vectors()):
            ch=challenge(v);fa=final(ch,data[j*2097152:(j+1)*2097152]);wd=work(ch,fa)
            if fa!=b32(v["final_activation_digest"]) or wd!=b32(v["work_digest"]):
                raise Fault(f"Officiële vector {j} mismatch; geen verbinding met pool")
            print("VECTOR",j,v["height"],"OK",flush=True)
        print("CMFD CONSENSUS PARITY: 8/8 OK",flush=True)
    def batch(self,chs,pool,jid,prepared=None,on_idle=None,defer=False):
        self.health()
        cancel=Path("cancel.job")
        cancel.unlink(missing_ok=True)
        requested=False
        lost=None
        if prepared is None:write_coeff(chs)
        else:write_coeff(chs,prepared)
        start=time.monotonic()
        try:
            self.app.stdin.write("GO8\n");self.app.stdin.flush()
        except OSError as exc:
            raise Fault("CUDA-commandofout") from exc
        marker=None
        try:
            while time.monotonic()-start<20:
                self.health()
                try:marker=self.q.get(timeout=.02)
                except queue.Empty:marker=None
                if marker is not None and marker not in ("BATCH_READY","BATCH_CANCELLED"):
                    raise Fault("Onverwachte workerstatus "+marker)
                if lost is None:
                    try:pool.drain()
                    except (ConnectionError,OSError) as exc:lost=exc
                if lost is None and on_idle is not None:
                    try:on_idle()
                    except Exception as exc:lost=exc
                if marker is not None:break
                if not requested and (lost is not None or pool.job[0]!=jid):
                    cancel.touch()
                    requested=True
            else:raise Fault("GPU timeout job-aware")
            us=max(1,int((time.monotonic()-start)*1e6))
            if lost is not None:raise lost
            if marker=="BATCH_CANCELLED":
                if not requested:raise Fault("Onverwachte annulering")
                return None,us,"cancelled"
            if pool.job[0]!=jid:return None,us,"obsolete"
            data=Path("final.bin").read_bytes()
            if len(data)!=8*2097152:raise Fault("Onvolledige batch")
            if defer:return data,us,"ready"
            return validate_cpu(chs,data),us,"ready"
        except OSError as exc:
            if marker not in ("BATCH_READY","BATCH_CANCELLED"):
                raise Fault("I/O-fout tijdens actieve batch") from exc
            raise
        finally:
            try:cancel.unlink(missing_ok=True)
            except OSError as exc:raise Fault("Annuleringsbestand niet opgeruimd") from exc
    def close(self):
        if self.app is not None and self.app.poll() is None:
            try:self.app.stdin.write("QUIT\n");self.app.stdin.flush();self.app.wait(timeout=8)
            except (OSError,sp.TimeoutExpired):self.app.kill();self.app.wait()
        if self.sensor.poll() is None:
            self.sensor.terminate()
            try:self.sensor.wait(timeout=5)
            except sp.TimeoutExpired:self.sensor.kill();self.sensor.wait()
        if self.app is not None and self.app.returncode!=0:
            raise Fault("Unclean worker exit")

class Pool:
    total_accepts=0
    total_rejects=0
    def __init__(self,payout):
        self.conn=None
        self.buffer=bytearray()
        self.job=None
        self.pending=set()
        self.accepts=0;self.rejects=0
        self.payout=payout
    def connect(self):
        ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.minimum_version=ctx.maximum_version=ssl.TLSVersion.TLSv1_3
        ctx.check_hostname=False;ctx.verify_mode=ssl.CERT_NONE
        with socket.create_connection((HOST,PORT),timeout=5) as raw:
            self.conn=ctx.wrap_socket(raw)
            # Ownership of underlying socket transferred to TLS.
        self.conn.settimeout(4)
        if not hmac.compare_digest(hashlib.sha256(self.conn.getpeercert(binary_form=True)).hexdigest(),PIN):
            raise Fault("TLS pin niet gelijk; STOP")
        first=receive(self.conn);expect_identity(first,"auth_challenge")
        send(self.conn,{"type":"hello","protocol_version":2,"network_id":list(NETWORK),
             "consensus_fingerprint":list(FINGERPRINT),"worker":cfg["worker"],
             "payout":list(self.payout),"payout_signature":[]})
        ack=receive(self.conn);expect_identity(ack,"hello_ack")
        self.session=u64(ack["session_id"])
        self.job=decode_job(receive(self.conn))
        self.announce()
        self.completed=0;self.micros=0
        self.conn.settimeout(.03)
    def announce(self):
        jid,b,st=self.job
        print("POOL JOB",b["height"],"nonces/share",round(2**256/(int.from_bytes(st,"big")+1),1),flush=True)
    def close(self):
        if self.conn is not None:self.conn.close()
    def send(self,msg):
        self.conn.settimeout(3)
        try:send(self.conn,msg)
        finally:self.conn.settimeout(.03)
    def drain(self):
        # TLS plaintext is incrementally framed; partial reads survive a timeout.
        deadline=time.monotonic()+1
        while True:
            if time.monotonic()>deadline:raise Fault("Pool input flood")
            try:data=self.conn.recv(65536)
            except (socket.timeout,ssl.SSLWantReadError):break
            if not data:raise ConnectionError("Pool heeft verbinding gesloten")
            self.buffer.extend(data)
            while len(self.buffer)>=4:
                n=struct.unpack_from(">I",self.buffer)[0]
                if not 1<=n<=MAX_FRAME:raise Fault("Ongeldige poolframelengte")
                if len(self.buffer)<n+4:break
                msg=parse(self.buffer[4:n+4]);del self.buffer[:n+4]
                if msg.get("type")=="job":
                    new=decode_job(msg)
                    if new[0]==self.job[0] and new!=self.job:raise Fault("Job-inhoud gewijzigd bij zelfde ID")
                    if new!=self.job:self.job=new;self.announce()
                elif msg.get("type")=="share_result":
                    self.result(msg)
                else:raise Fault("Unexpected pool message")
    def result(self,msg):
        fields(msg,"type result")
        r=msg["result"]
        fields(r,"job_id nonce accepted block_accepted code session")
        key=(bytes32(r["job_id"]),u64(r["nonce"]))
        if key not in self.pending:raise Fault("Unmatched share")
        session=r["session"]
        fields(session,"session_id connected worker payout accepted_shares rejected_shares pool_blocks credited_devnet_atoms")
        if (u64(session["session_id"])!=self.session or session["connected"] is not True
                or session["worker"]!=cfg["worker"] or not isinstance(session["payout"],str)
                or session["payout"].lower()!=self.payout.hex()):
            raise Fault("Session or payout mismatch")
        for field in ("accepted_shares","rejected_shares","pool_blocks","credited_devnet_atoms"):
            u64(session[field])
        code=r["code"]
        accepted=("share_accepted","block_accepted")
        rejected=("stale_job","duplicate_share","job_share_limit","share_rate_limited",
                  "share_verifier_busy","verifier_busy","low_difficulty_share","invalid_chain_proof")
        if (code not in accepted+rejected or r["accepted"] is not (code in accepted)
                or r["block_accepted"] is not (code=="block_accepted")):
            raise Fault("Inconsistent share status")
        self.pending.remove(key)
        if r["accepted"]:
            self.accepts+=1;Pool.total_accepts+=1
            print("SHARE ACCEPTED",code,flush=True)
        else:
            self.rejects+=1;Pool.total_rejects+=1
            print("SHARE REJECTED",code,flush=True)
            if code in ("low_difficulty_share","invalid_chain_proof"):raise Fault("Consensus rejection")
    def progress(self,n,micros):
        self.completed+=n;self.micros+=micros
        self.send({"type":"work_progress","completed_work":self.completed,"search_micros":self.micros})
    def submit(self,jid,nonce,digest,st):
        if self.job[0]!=jid or digest>st:return
        key=(jid,nonce)
        if key in self.pending:raise Fault("Dubbele lokale submit")
        self.pending.add(key)
        self.send({"type":"submit_share","job_id":list(jid),"nonce":nonce})
        print("SHARE SUBMITTED",flush=True)

def main(bank,stamp,tmp,payout,offline):
    if origin(bytes(range(0xa1,0xc1)),7)!=14717289378212294996:raise Fault("Nonce-origin vector mismatch")
    st=Path(bank).stat()
    if stamp!=str((st.st_ino,st.st_size,st.st_mtime_ns)):raise Fault("Bank gewijzigd")
    if payout!=b32(cfg["payout"]):raise Fault("Payout mismatch")
    cpu=CPUPipeline()
    worker=None
    try:
        worker=Worker(bank,tmp)
        worker.parity()
        worker.health()
        if offline:return
        cursors=OrderedDict()
        failures=0;total=0;micros=0;last=0;last_progress=0;obsolete=0;cancelled=0;cancel_us=0;wall=time.monotonic()
        while True:
            pool=Pool(payout)
            try:
                pool.connect()
                def drain_previous(wait=False):
                    nonlocal obsolete
                    obsolete+=cpu.finish(pool,wait)
                while True:
                    worker.health();pool.drain()
                    drain_previous()
                    jid,b,st=pool.job
                    k=(jid,pool.session)
                    start=cursors.get(k,origin(*k))
                    nonces,chs,prepared=cpu.prepare(k,b,start)
                    cursors[k]=(start+8)&MASK;cursors.move_to_end(k)
                    if len(cursors)>128:cursors.popitem(last=False)
                    data,us,state=worker.batch(chs,pool,jid,prepared,drain_previous,True)
                    micros+=us;pool.micros+=us
                    failures=0
                    if state=="cancelled":
                        cancelled+=1;cancel_us+=us
                    else:
                        total+=8;pool.completed+=8
                    pool.drain()
                    drain_previous(True)
                    if state!="cancelled":
                        if state=="obsolete" or pool.job[0]!=jid:obsolete+=8
                        elif data is not None:
                            cpu.queue_validation(jid,pool.session,nonces,st,chs,data)
                    now=time.monotonic()
                    if now-last_progress>=15:
                        pool.send({"type":"work_progress","completed_work":pool.completed,"search_micros":pool.micros})
                        last_progress=now
                    if now-last>=30:
                        print("FW/s",round(total*1e6/micros,4),"evaluated",total,"accepted",Pool.total_accepts,"rejected",Pool.total_rejects,"W",worker.watts,"C",worker.temp,flush=True);last=now
                        print(f"NATIVE LIVE evaluated {total} superseded {obsolete} wall_fw {total/max(1,now-wall):.4f}",flush=True)
                        print(f"JOB_AWARE cancelled_batches {cancelled} cancel_seconds {cancel_us/1e6:.3f} useful_fw {(total-obsolete)/max(1,now-wall):.4f}",flush=True)
                    if now==last:
                        print("CPU_PIPE hits",cpu.hits,"misses",cpu.misses,"validated",cpu.validated,flush=True)
                    # A lost result is not retried. Disconnect rather than accumulating indefinitely.
                    if len(pool.pending)>16:raise ConnectionError("Te veel onbeantwoorde shares")
            except (ConnectionError,OSError) as exc:
                obsolete+=cpu.discard()
                failures+=1
                print("Poolverbinding verloren",type(exc).__name__,"poging",failures,flush=True)
                if failures>=5:raise Fault("Pool connection unstable") from exc
                for _ in range(min(60,5*2**failures)):
                    worker.health();time.sleep(1)
            finally:pool.close()
    finally:
        try:cpu.close()
        finally:
            if worker is not None:worker.close()
