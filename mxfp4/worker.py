"""Frozen RSI training entry point. Input, clock, reference and board observations live here."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import select
import time
from contextlib import redirect_stdout

MODEL=Path("/work/models/openPangu-Embedded-7B")
HASHES={"train":"63a0bc0be33c711d041b28c2eb0a6d42d4fb2a032f5d426bf01bef13ea2141cf",
        "holdout":"c9e4fd2c4641ac5cce0ae9785e3c09230b2fdc91a7d9036c615332fcb32257e5"}
FLOPS=6*(34*(2*4096*4096+2*4096*1024+3*4096*12800)+4096*153376)+6*34*4096*4097
TOTAL=8030887936
STEPS,WARMUP,SEQ,ROWS,WORLD=10,4,4096,8,8

class Sampler:
    def __init__(self):
        self.peak=[0]*WORLD
        self.history=[]
        self.failed=0
        import ctypes
        self.dcmi=ctypes.CDLL("/usr/local/dcmi/libdcmi.so")
        self.readout=(ctypes.c_uint32*16)()
        if self.dcmi.dcmiv2_init()!=0:
            raise RuntimeError("DCMI init failed")
    def observe(self):
        sizes=[]
        for dev in range(WORLD):
            if self.dcmi.dcmiv2_get_device_hbm_info(dev,self.readout)!=0:
                raise RuntimeError(f"DCMI device {dev}")
            sizes.append(self.readout[4]+(self.readout[5]<<32))
        self.peak=list(map(max,self.peak,sizes))
        self.history.append([round(time.monotonic(),4),*sizes])
    def collect(self):
        self.observe()
        print("monitor-ready", flush=True)
        while not select.select([sys.stdin], [], [], 0.10)[0]:
            try:
                self.observe()
            except Exception:
                self.failed += 1
        self.observe()
        raw=(json.dumps(self.history)+"\n").encode()
        Path("../board.json").write_bytes(raw)
        return dict(devices=list(range(WORLD)),samples=len(self.history),failed_samples=self.failed,physical_ids=list(range(WORLD)),
                    gap=max(b[0]-a[0] for a,b in zip(self.history,self.history[1:])),
                    peak_mib=self.peak,sha256=hashlib.sha256(raw).hexdigest())

class Board:
    """An independent DCMI process avoids long Python pauses during NPU setup."""
    def start(self):
        self.proc = subprocess.Popen([sys.executable, "-Bu", str(Path(__file__).resolve()), "--board"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        if self.proc.stdout.readline().strip() != "monitor-ready":
            raise RuntimeError("DCMI process failed to start")
    def finish(self):
        data, _ = self.proc.communicate("stop", timeout=30)
        if self.proc.returncode:
            raise RuntimeError("DCMI process failed")
        return json.loads(data)

def get_batches(split,rank,micro,device):
    import numpy as np
    import torch
    raw=Path("/work/inputs-pangu-10bt-v1",split+".i32").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=HASHES[split]:
        raise ValueError("Wrong FineWeb-Edu 10BT token stream")
    ids=np.frombuffer(raw,dtype="<i4")
    length = 1000 if split=="train" else 100
    assert ids.size==length*WORLD*ROWS*SEQ+1 and ROWS%micro==0
    def slices(a):
        return a.reshape(length,WORLD,ROWS,SEQ)[:,rank].copy().reshape(-1,micro,SEQ)
    x,y=slices(ids[:-1]),slices(ids[1:])
    fingerprint=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()
    # Keep the 1000-step token stream in host memory and transfer one microbatch
    # at a time.
    xx,yy=[torch.from_numpy(a) for a in (x,y)]
    def batches():
        for i,j in zip(xx.unbind(),yy.unbind()):
            yield {"input_ids":i.to(device=device,dtype=torch.long),
                   "labels":j.to(device=device,dtype=torch.long)}
    return batches(),fingerprint

def main(req):
    rank=int(req["rank"])
    assert rank==req["local_rank"]==req["device"]==req["input"]["rank"]
    assert req["workload"]["sequence_length"]==SEQ and req["workload"]["global_batch_size"]==ROWS*WORLD
    STEPS=req["workload"]["steps"]
    assert STEPS>=10 and req["workload"]["warmup"] == WARMUP
    assert req["world_size"]==WORLD and req["phase"]=="train"
    config=json.loads(Path("variant.json").read_text())
    reference=config["engine"]=="fsdp"
    split=req["input"]["split"]
    if split not in HASHES or os.environ.get("MM_FSDP_BACKEND") != "pytorch":
        raise ValueError("Expected ordered training stream and no Training FSDP patch")
    monitor=Board() if rank==0 else None
    if monitor:
        monitor.start()
    import torch
    import torch_npu
    import torch.distributed as dist
    from datetime import timedelta
    device=torch.device(f"npu:{rank}")
    torch.npu.set_device(device)
    props=torch.npu.get_device_properties(rank)
    torch.npu.set_compile_mode(jit_compile=False)
    import random
    import numpy as np
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.npu.manual_seed_all(42)
    torch.use_deterministic_algorithms(True, warn_only=False)
    def check_determinism():
        assert torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled()
        assert torch.initial_seed()==42 and torch.npu.initial_seed()==42
        assert os.environ["PYTHONHASHSEED"]=="42" and os.environ["HCCL_DETERMINISTIC"].lower()=="true"
        assert os.environ["CLOSE_MATMUL_K_SHIFT"]=="1"
    check_determinism()
    print(f"DETERMINISTIC rank={rank} seed=42 torch_strict=1 HCCL=True CLOSE_MATMUL_K_SHIFT=1",flush=True)
    dist.init_process_group("hccl",device_id=device,timeout=timedelta(seconds=750))
    try:
        for dtype in (torch.bfloat16,torch.float32):
            a=torch.full((512,),rank+1,dtype=dtype,device=device)
            dist.all_reduce(a)
            total=WORLD*(WORLD+1)//2
            assert (a==total).all().item()
            a=a.repeat(WORLD)
            b=torch.empty(512,dtype=dtype,device=device)
            dist.reduce_scatter_tensor(b,a)
            assert (b==total*WORLD).all().item()
        micro=1 if reference else int(config.get("micro_batch",1))
        batches,digest=get_batches(split,rank,micro,device)
        if reference:
            from reference import Reference
            engine=Reference(MODEL,device,SEQ,micro,ROWS//micro,batches)
        else:
            from engine import Engine
            engine=Engine(MODEL,device,config,batches,ROWS//micro)
        dist.barrier()
        torch.npu.synchronize()
        durations=[]
        curve=[]
        short=req.get("gate") in ("L1","L2")
        count=8 if short else STEPS
        t0=prev=time.perf_counter()
        for i in range(1,count+1):
            check_determinism()
            loss=float(engine.step(i))
            torch.npu.synchronize()
            now=time.perf_counter()
            durations.append(now-prev)
            prev=now
            if not math.isfinite(loss) or loss<=0:
                raise FloatingPointError(f"step {i} invalid loss {loss}")
            curve.append(loss)
            if rank == 0:
                print(f'RSI_STEP {i}', flush=True)
            print(f"step={i} loss={loss:.9f} local_s={durations[-1]:.6f} "
                  f"peak_MB={torch.npu.max_memory_allocated()/1e6:.0f} reserved_MB={torch.npu.max_memory_reserved()/1e6:.0f}",
                  flush=True)
            # Preserve the synchronization point of the original 10-step run.
            if i==5:
                dist.barrier()
                torch.npu.synchronize()
                prev=time.perf_counter()
        window=durations[WARMUP:10]
        # HCCL MAX after the window keeps the per-step synchronization outside
        # the timed code. Each step already includes full optimizer and loss sync.
        times=torch.tensor(window,dtype=torch.float32,device=device)
        dist.all_reduce(times,op=dist.ReduceOp.MAX)
        global_times=times.cpu().tolist()
        elapsed=sum(global_times)
        tokens=len(window)*ROWS*SEQ
        check_determinism()
        audit=engine.audit()
        audit.update(seed=42,deterministic=True,hccl_deterministic=True,close_matmul_k_shift=True)
        assert audit["elements"]==TOTAL and audit["updates"]==audit["max_updates"]==count, audit
        mfu=FLOPS*tokens/elapsed/432e12
        art=dict(benchmark=dict(tokens=tokens,seconds=elapsed,step_seconds=global_times,
                    local_step_seconds=window,warmup_seconds=sum(durations[:WARMUP])),
                 performance_steps=[WARMUP+1,min(count,10)],accuracy_steps=count,mfu=mfu,flops_per_token=FLOPS,bf16_tflops=432,loss=curve,
                 peak_allocated=torch.npu.max_memory_allocated(),peak_reserved=torch.npu.max_memory_reserved(),
                 split=split,stream=HASHES[split],rank_sha256=digest,engine=config["engine"],
                 audit=audit,cpu_verify_cache_keys=["turbo-public-10bt-v1-seed42-deterministic-4096x10-"+split],hccl=["bf16","fp32"],
                 device=rank,seq_length=SEQ,soc=props.name,torch=torch.__version__,torch_npu=torch_npu.__version__,
                 micro_batch=micro,accumulation=ROWS//micro,all_local_seconds=durations)
        dist.barrier()
        if monitor:
            art["board"]=monitor.finish()
        return {"binding":{"rank":rank,"device":rank,"backend":"hccl"},
                "metrics":{"updates":[count],"elements":[audit["elements"]],"tokens":[tokens],"holdout":[int(split=="holdout")]},
                "artifacts":art}
    finally:
        dist.destroy_process_group()

if __name__=="__main__":
    if sys.argv[1:] == ["--board"]:
        print(json.dumps(Sampler().collect()), flush=True)
        sys.exit(0)
    request=json.load(sys.stdin)
    with redirect_stdout(sys.stderr):
        result=main(request)
    print(json.dumps(result,allow_nan=False),flush=True)
