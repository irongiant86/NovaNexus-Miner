"""Standard library only. No workers, hardware, sockets or native libraries."""
import hashlib
import ipaddress
import os
import tempfile
import io
import json
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from contextlib import redirect_stdout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import settings
import launch
sys.path.insert(0,str(ROOT/"tests"))
import accept_device
import thermal
import pins

example = json.loads((ROOT/"config.example.json").read_text())
pay = bytes(range(4,36))
cert = b"synthetic leaf"
data = dict(example, payout=pay.hex(), worker="test", pool_host=str(ipaddress.ip_address(bytes([192,0,2,1]))),
            parameter_set=bytes(32).hex(),
            pool_port=1234, certificate_sha256=hashlib.sha256(cert).hexdigest())
settings.cfg = data
settings.HOST, settings.PORT, settings.PIN = (data[k] for k in ("pool_host","pool_port","certificate_sha256"))
settings.NETWORK = settings.PS = settings.MODEL = bytes(32)
settings.FINGERPRINT, settings.raw_vectors = pay, {}
with patch.dict(sys.modules, {"blake3":Mock()}), patch("ctypes.CDLL",return_value=Mock()):
    import controller as c
    import pool_protocol as protocol

def frame(message):
    b = json.dumps(message).encode()
    return struct.pack(">I",len(b))+b

def identity(kind):
    extra = dict(nonce=list(pay)) if kind=="auth_challenge" else dict(session_id=2,accounting_semantics="",persistence="")
    return dict(type=kind,protocol_version=2,network_id=list(bytes(32)),consensus_fingerprint=list(pay),**extra)

def reply():
    session = dict(payout=pay.hex(),accepted_shares=1,rejected_shares=0,pool_blocks=0,
                   session_id=2,worker=data["worker"],connected=True,credited_devnet_atoms=0)
    return dict(type="share_result",result=dict(job_id=list(pay),nonce=1,accepted=True,
             block_accepted=False,code="share_accepted",session=session))

class Checks(unittest.TestCase):
    def test_examples(self):
        with self.assertRaises(ValueError):
            settings.validate(example)
        settings.validate(data)
        for field,value in (("payout","00"*32),("payout","zz"*32),("payout","12"),
                            ("pool_port",True),("certificate_sha256",""),("model","-"),
                            ("pool_host","pool.invalid"),("worker","a b")):
            with self.assertRaises(ValueError):
                settings.validate(dict(data,**{field:value}))
        with self.assertRaises(ValueError):
            settings.unique([("a",1),("a",2)])

    def test_bad_model_size(self):
        with self.assertRaises(ValueError):
            launch.verify_model(ROOT/"candidate.patch")

    def test_offline_exit(self):
        st = SimpleNamespace(st_ino=12,st_size=34,st_mtime_ns=56)
        with patch.object(c,"origin",return_value=14717289378212294996), \
             patch.object(c,"Path") as path, patch.object(c,"CPUPipeline") as cpu, \
             patch.object(c,"Worker") as worker, patch.object(c,"Pool") as pool:
            path.return_value.stat.return_value = st
            with self.assertRaises(c.Fault):
                c.main("model","changed","scratch",pay,True)
            worker.assert_not_called()
            c.main("model","(12, 34, 56)","scratch",pay,True)
            worker.return_value.parity.assert_called_once()
            worker.return_value.health.assert_called_once()
            worker.return_value.close.assert_called_once()
            cpu.return_value.close.assert_called_once()
            pool.assert_not_called()

    def test_bad_manifest(self):
        fake = Mock()
        fake.lstat.return_value = SimpleNamespace(st_mode=0o100400,st_size=6442975416)
        fake.lstat.return_value.st_ino = 1
        fake.lstat.return_value.st_mtime_ns = 1
        import unittest.mock
        fake.open = unittest.mock.mock_open(read_data=bytes(184))
        hasher = Mock()
        hasher.return_value.digest.return_value = pay
        with patch.dict(sys.modules,{"blake3":SimpleNamespace(blake3=hasher)}):
            with self.assertRaisesRegex(ValueError,"Manifest"):
                launch.verify_model(fake)
        hasher.assert_called_once_with(bytes(184),derive_key_context="CMFD/FORGEMATRIX/V2/MANIFEST")

    def test_tls(self):
        for leaf in [b"wrong",cert]:
            with patch.object(c.ssl,"SSLContext") as context, patch.object(c.socket,"create_connection"), \
                 patch.object(c,"send") as send, patch.object(c,"receive") as read, patch.object(c,"decode_job"):
                tls = context.return_value
                tls.wrap_socket.return_value.getpeercert.return_value = leaf
                pool = c.Pool(pay)
                pool.announce = Mock()
                read.side_effect = [identity("auth_challenge"),dict(identity("hello_ack"),session_id=2),{}]
                if leaf!=cert:
                    with self.assertRaises(c.Fault):
                        pool.connect()
                    send.assert_not_called()
                    read.assert_not_called()
                else:
                    pool.connect()
                    send.assert_called_once()
                    self.assertEqual(send.call_args.args[1]["payout"],list(pay))
                    self.assertEqual(send.call_args.args[1]["worker"],data["worker"])
                self.assertEqual(tls.minimum_version,tls.maximum_version)
                self.assertEqual(tls.minimum_version,c.ssl.TLSVersion.TLSv1_3)

    def test_frames(self):
        for n in (0,protocol.MAX_FRAME+1):
            with self.assertRaises(ValueError):
                protocol.receive(Mock(recv=Mock(return_value=struct.pack(">I",n))))
        for k,v in (("protocol_version",1),("network_id",list(pay)),("consensus_fingerprint",[])):
            with self.assertRaises(ValueError):
                protocol.expect_identity(dict(identity("hello_ack"),**{k:v}),"hello_ack")
        for bad in (True,-1,2**64):
            with self.assertRaises(c.Fault):
                c.u64(bad)

    def test_share(self):
        pool = c.Pool(pay)
        pool.job = (pay,{},pay)
        pool.send = Mock()
        pool.submit(bytes(32),1,pay,pay)
        pool.submit(pay,1,pay,bytes(32))
        pool.send.assert_not_called()
        with redirect_stdout(io.StringIO()):
            pool.submit(pay,1,pay,pay)
        pool.send.assert_called_once()
        with self.assertRaises(c.Fault):
            pool.submit(pay,1,pay,pay)
        pool.session=2
        message=reply()
        message["result"]["session"]["payout"]=bytes(32).hex()
        wire = frame(message)
        pool.conn = Mock(recv=Mock(side_effect=[wire[:3],TimeoutError(),wire[3:]]))
        pool.drain()
        with self.assertRaises(c.Fault):
            pool.drain()
        self.assertEqual(pool.accepts,0)

    def test_stale(self):
        pipe = c.CPUPipeline.__new__(c.CPUPipeline)
        pipe.validated = 0
        pool = Mock(session=2,job=(pay,{},pay))
        pipe.pending = (pay,1,range(8),pay,Mock())
        self.assertEqual(pipe.finish(pool,True),8)
        pool.submit.assert_not_called()

    def test_cancel(self):
        worker = c.Worker.__new__(c.Worker)
        worker.health = Mock()
        worker.app = Mock()
        worker.q = Mock(get=Mock(side_effect=[None,"BATCH_CANCELLED"]))
        pool = SimpleNamespace(job=(bytes(32),),drain=Mock())
        with patch.object(c,"Path") as path, patch.object(c,"write_coeff"):
            self.assertEqual(worker.batch([],pool,pay)[2],"cancelled")
            path.return_value.touch.assert_called_once()
            self.assertEqual(path.return_value.unlink.call_count,2)

    def test_thermal(self):
        for line in ("gpu@82C","missing"):
            worker = c.Worker.__new__(c.Worker)
            worker.sensor = SimpleNamespace(stdout=[line])
            worker.monitor()
            self.assertIsInstance(worker.sensor_fault,c.Fault)
            self.assertIn("Temperatuurgrens",str(worker.sensor_fault))
            with self.assertRaises(c.Fault):
                worker.health()

    def test_strict_settings(self):
        for key, value in [("pool_host",None),("pool_host","example.org"),("pool_host",17),
                           ("worker",None),("worker","a"*33),("worker","label\n"),
                           ("pool_port",0),("pool_port",65536),("pool_port",1.0),
                           ("scratch","/a/../b"),("model","/bad\0"),("scratch",data["model"]),
                           ("payout",bytes(range(32)).hex()),("payout","ff"*31+"fe"),
                           ("parameter_set","a"*63),("certificate_sha256","ff"*32),
                           ("certificate_sha256","ab "*32),("extra",1)]:
            with self.assertRaises(ValueError):
                settings.validate(dict(data,**{key:value}))
        for key in data:
            with self.assertRaises(ValueError):
                settings.validate({k:v for k,v in data.items() if k!=key})

    def test_config_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"config"
            f.write_text(json.dumps(data))
            f.chmod(0o644)
            with self.assertRaises(ValueError):settings.configure(f)
            f.chmod(0o600)
            with self.assertRaisesRegex(ValueError,"Protocol identity"):settings.configure(f)
            link=Path(tmp)/"link"
            link.symlink_to(f)
            with self.assertRaises(ValueError):settings.configure(link)
            link.unlink()
            os.link(f,link)
            with self.assertRaises(ValueError):settings.configure(f)
            link.unlink()
            for bad in [b"{}",b" "*16385,b'{"a":1,"a":2}',b'\xff']:
                f.write_bytes(bad)
                with self.assertRaises(ValueError):settings.configure(f)
        with patch.object(pins,"VECTORS",""):
            with self.assertRaisesRegex(ValueError,"Vector file"):settings.load_inputs(data)

    def test_protocol_strict(self):
        for payload in [b"[]",b"null",b'{"type":3}',b"\xff",b'{"type":"job","type":"job"}',
                        b'{"type":"job","job":{"a":1,"a":2}}',b'{"type":"job","job":NaN}',
                        b'{"type":"job","job":1.0}']:
            with self.assertRaises(ValueError):
                protocol.parse(payload)
        for key,bad in [("protocol_version",2.0),("nonce",None),("extra",False),
                        ("network_id",32),("network_id",[False]*32),("nonce",[256]*32),
                        ("consensus_fingerprint",list(bytes(32)))]:
            with self.assertRaises(ValueError):
                protocol.expect_identity(dict(identity("auth_challenge"),**{key:bad}),"auth_challenge")
        with self.assertRaises(ConnectionError):
            protocol.receive(Mock(recv=Mock(side_effect=[b"\x00",b""])))
        msg=identity("hello_ack")
        wire=frame(msg)
        self.assertEqual(protocol.receive(Mock(recv=Mock(side_effect=[wire[:1],wire[1:4],wire[4:]]))),msg)
        with self.assertRaises(ValueError):protocol.send(Mock(),dict(type="x"*protocol.MAX_FRAME))

    def test_handshake_identity(self):
        for bad_index in range(2):
            messages=[identity("auth_challenge"),identity("hello_ack")]
            messages[bad_index]["consensus_fingerprint"]=list(bytes(32))
            with patch.object(c.ssl,"SSLContext") as ctx, patch.object(c.socket,"create_connection"), \
                 patch.object(c,"send") as send, patch.object(c,"receive",side_effect=messages):
                ctx.return_value.wrap_socket.return_value.getpeercert.return_value=cert
                with self.assertRaises(ValueError):c.Pool(pay).connect()
                self.assertEqual(send.call_count,bad_index)

    def test_job(self):
        b=dict(network_id=list(bytes(32)),previous_block=list(pay),transaction_root=list(pay),
               target=list(pay),timestamp=2**64-1,height=123)
        job=dict(challenge=b,job_id=list(pay),share_target=list(pay))
        msg=dict(type="job",job=job)
        self.assertEqual(c.decode_job(msg)[0],pay)
        for bad in [dict(msg,type="other"),dict(msg,extra=1),dict(msg,job=dict(job,extra=1)),
                    dict(msg,job=dict(job,share_target=list(bytes(32))))]:
            with self.assertRaises((ValueError,c.Fault)):c.decode_job(bad)
        pool=c.Pool(pay)
        pool.job=c.decode_job(msg)
        for key,value in [("network_id",list(pay)),("height",True),("timestamp",-1),
                          ("extra",2),("target",[False]*32),("previous_block",[0])]:
            with self.assertRaises((ValueError,c.Fault)):
                c.decode_job(dict(msg,job=dict(job,challenge=dict(b,**{key:value}))))
        b["height"]+=1
        pool.conn=Mock(recv=Mock(side_effect=[frame(msg)]))
        with self.assertRaises(c.Fault):pool.drain()

    def test_result(self):
        pool=c.Pool(pay)
        pool.session=2
        pool.pending.add((pay,1))
        for field,value in [("block_accepted",True),("code","bogus"),("accepted",1),("nonce",2),
                            ("session_id",3),("worker","wrong"),("accepted_shares",True),("connected",False)]:
            msg=reply()
            r=msg["result"]
            (r if field in r else r["session"])[field]=value
            with self.assertRaises(c.Fault):pool.result(msg)
        with redirect_stdout(io.StringIO()):
            pool.result(reply())
        self.assertEqual(pool.accepts,1)
        with self.assertRaises(c.Fault):pool.result(reply())

    def test_dropped_batch(self):
        worker=c.Worker.__new__(c.Worker)
        worker.app=Mock()
        worker.health=Mock()
        worker.q=Mock(get=Mock(side_effect=[None,"BATCH_CANCELLED"]))
        pool=Mock(drain=Mock(side_effect=ConnectionError()))
        with patch.object(c,"Path") as path,patch.object(c,"write_coeff"):
            with self.assertRaises(ConnectionError):worker.batch([],pool,pay)
            path.return_value.touch.assert_called_once()
            self.assertEqual(path.return_value.unlink.call_count,2)
            worker.q.get.side_effect=["BATCH_CANCELLED"]
            with self.assertRaises(c.Fault):worker.batch([],Mock(),pay)
            path.return_value.read_bytes.assert_not_called()

    def test_temperature_and_cleanup(self):
        worker=c.Worker.__new__(c.Worker)
        worker.sensor_fault=None
        worker.last_sensor=c.time.monotonic()-9
        with self.assertRaises(c.Fault):worker.health()
        worker.sensor=Mock(poll=Mock(return_value=None))
        worker.app=Mock(poll=Mock(return_value=None))
        for proc in (worker.sensor,worker.app):
            proc.wait.side_effect=[c.sp.TimeoutExpired("test",1),0]
        with self.assertRaisesRegex(c.Fault,"Unclean worker exit"):worker.close()
        for proc in (worker.sensor,worker.app):proc.kill.assert_called_once()
        worker.sensor.wait.side_effect=None
        with patch.object(c.Worker,"start",side_effect=OSError()),patch.object(c.sp,"Popen",return_value=worker.sensor):
            with self.assertRaises(OSError):c.Worker("model","scratch")
            self.assertEqual(worker.sensor.terminate.call_count,2)

    def test_parity_failure_cannot_connect(self):
        st=SimpleNamespace(st_ino=12,st_size=34,st_mtime_ns=56)
        with patch.object(c,"origin",return_value=14717289378212294996),patch.object(c,"Path") as path, \
             patch.object(c,"Worker") as worker,patch.object(c,"Pool") as pool:
            path.return_value.stat.return_value=st
            worker.return_value.parity.side_effect=c.Fault("bad vector")
            for offline in (True,False):
                with self.assertRaises(c.Fault):c.main("bank","(12, 34, 56)","scratch",pay,offline)
            self.assertEqual(worker.return_value.close.call_count,2)
            pool.assert_not_called()

    def test_bad_frame_during_work(self):
        for wire in [bytes(4),struct.pack(">I",protocol.MAX_FRAME+1),frame([]),frame(dict(type="unknown"))]:
            pool=c.Pool(pay)
            pool.conn=Mock(recv=Mock(side_effect=[wire,TimeoutError()]))
            with self.assertRaises((ValueError,c.Fault)):pool.drain()

    def test_smart(self):
        good=dict(temperature_sensor_1=352,temperature=352,critical_warning=0,media_errors=0)
        with patch.object(thermal.subprocess,"check_output") as smart:
            smart.return_value=json.dumps(good)
            self.assertEqual(thermal.check("/dev/nvme0",353),352)
            for key,value in [("temperature_sensor_1",353),("temperature",353),("temperature",230),
                              ("media_errors",1),("critical_warning",True),("temperature_sensor_1",357)]:
                smart.return_value=json.dumps(dict(good,**{key:value}))
                with self.assertRaises((ValueError,RuntimeError)):thermal.check("/dev/nvme0",357 if value==357 else 353)
            smart.return_value=b'{}'
            with self.assertRaises(KeyError):thermal.check("/dev/nvme0",357)
            with self.assertRaises(ValueError):thermal.check("/dev/notnvme",357)
        with patch.object(thermal,"Path"), patch.object(thermal,"check",side_effect=RuntimeError()), \
             patch.object(thermal.subprocess,"run") as stop,redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):thermal.main(["--cool"])
            stop.assert_not_called()
            with self.assertRaises(SystemExit):thermal.main([])
            stop.assert_called_once()

    def test_service_guards(self):
        fs=SimpleNamespace(f_bavail=7*1024**3,f_frsize=1)
        scratch=Mock()
        scratch.lstat.return_value=SimpleNamespace(st_mode=0o40700,st_uid=123,st_dev=1)
        def run(memory=5*1024**3,swap=0,controller="/dev/nvme0",active=0):
            with patch.object(launch.os,"getuid",return_value=123),patch.object(launch.platform,"machine",return_value="aarch64"), \
                 patch.object(launch,"Path") as path,patch.object(launch.os,"statvfs",return_value=fs), \
                 patch.object(launch.subprocess,"run",return_value=SimpleNamespace(returncode=active)):
                path.return_value.name=controller.rsplit("/",1)[-1]
                path.return_value.read_text.side_effect=["0::/system.slice/nn-miner.service",controller]
                path.return_value.__truediv__.return_value.read_text.side_effect=[str(memory),str(swap)]
                path.return_value.resolve.return_value.parts=("nvme0","nvme0n1","nvme0n1p1")
                launch.guards(scratch)
        run()
        for bad in [dict(memory=5*1024**3+1),dict(swap=1),dict(controller="/dev/nvme1"),
                    dict(active=1),dict(controller="/dev/nvme0n1")]:
            with self.assertRaises(RuntimeError):run(**bad)
        fs.f_bavail-=1
        with self.assertRaises(RuntimeError):run()
        scratch.lstat.return_value.st_mode=0o40755
        with self.assertRaises(ValueError):run()

    def test_acceptance_sequence(self):
        ctrl,worker,record=Mock(),Mock(),Mock()
        ctrl.prepare_cpu.return_value=(None,[pay]*8,b"")
        with patch.object(accept_device,"Path") as path,patch.object(accept_device.time,"sleep"):
            file=path.return_value
            file.exists.return_value=False
            file.read_bytes.side_effect=[bytes(2097152*n) for n in (8,4,8,8,4)]
            accept_device.exercise(ctrl,worker,range(8),record)
            worker.parity.assert_called_once()
            self.assertEqual([x.args[0] for x in worker.wait.call_args_list],
                             ["BATCH_READY"]*2+["BATCH_CANCELLED"]+["BATCH_READY"]*2)
            self.assertEqual([x.args[0] for x in record.call_args_list],
                             ["startup","case0","case1","case3","case4"])
            self.assertEqual(ctrl.final.call_count,24)
            file.touch.assert_called_once_with(exist_ok=False)
            file.read_bytes.side_effect=[b"",b""]
            with self.assertRaises(RuntimeError):
                accept_device.exercise(ctrl,worker,range(8),record)

    def test_entry_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=dict(data,scratch=tmp)
            for mode in ("check","parity","mine"):
                with patch.dict(sys.modules,{"controller":c}),patch.object(sys,"argv",["launch.py",mode,"/config"]),patch.object(settings,"configure"), \
                     patch.object(settings,"cfg",cfg),patch.object(launch,"guards") as guard, \
                     patch.object(launch,"verify_model",return_value="stamp"),patch.object(c,"vectors",return_value=[]), \
                     patch.object(c,"origin",return_value=14717289378212294996),patch.object(c,"write_coeff"), \
                     patch.object(c,"main") as main,redirect_stdout(io.StringIO()):
                    old=Path.cwd()
                    launch.main()
                    self.assertEqual(old,Path.cwd())
                    self.assertEqual(list(Path(tmp).iterdir()),[])
                    if mode=="check":
                        guard.assert_not_called()
                        main.assert_not_called()
                    else:
                        self.assertEqual(guard.call_count,2)
                        self.assertIs(main.call_args.args[-1],mode=="parity")
                        guard.side_effect=RuntimeError()
                        with self.assertRaises(RuntimeError):launch.main()
                        main.assert_called_once()

if __name__=="__main__":
    with patch.dict(sys.modules,{"blake3":Mock()}):
        unittest.main()
