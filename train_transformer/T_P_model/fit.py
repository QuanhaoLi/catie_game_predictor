"""One independent process per GPU. This entry point never opens a test file."""
import argparse, hashlib, json, math, os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from data_processing.pack import readbin
from models.weighting import MODES,weights
from train_transformer.batch_policy import select_microbatch
from train_transformer.T_P_model.model import MODEL_SPECS,WDL

CONT = [0,1,5,6]

def moments(data):
    s = np.zeros(4)
    ss = np.zeros(4)
    for i in range(0,len(data),16384):
        x = data["x"][i:i+16384].astype(np.float64)
        q = x[:,15]
        if (not np.isfinite(x).all() or q[:,2:5].any()
            or not (x[:,:15,2:5].sum(-1)==1).all()
            or not np.array_equal(q[:,1]+q[:,0]/2,data["r"][i:i+len(x)])):
            raise ValueError("invalid inputs")
        c = q[:,CONT]
        s += c.sum(0)
        ss += (c*c).sum(0)
    avg = s/len(data)
    sd = np.sqrt(np.maximum(ss/len(data)-avg*avg,0))
    sd[sd<1e-6] = 1
    return avg.astype("f4"),sd.astype("f4")

def features(records,mu,sd,device):
    x = records["x"].copy()
    x[:,:,CONT] = (x[:,:,CONT] - mu)/sd
    return torch.from_numpy(x).to(device)

@torch.no_grad()
def predict(model,data,mu,sd,device,batch):
    model.eval()
    logits = []
    for i in range(0,len(data),batch):
        x = features(data[i:i+batch],mu,sd,device)
        logits.append(model(x).cpu().double().numpy())
    z = np.concatenate(logits)
    z -= z.max(axis=1,keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1,keepdims=True)

def valid_loss(data,p):
    nll = -np.log(p[np.arange(len(p)),data["y"]].clip(1e-15,1))
    _,i,n = np.unique(data["g"],return_inverse=True,return_counts=True)
    return (nll/n[i]).sum()/len(n)

class BatchSampler:
    def __init__(self,active,batch,seed):
        self.active=np.asarray(active)
        self.batch=int(batch)
        self.rng=np.random.default_rng(seed)
        self.perm=self.rng.permutation(self.active)
        self.i=0
    def __next__(self):
        parts = []
        left = self.batch
        while left:
            n = min(left,len(self.perm)-self.i)
            parts.append(self.perm[self.i:self.i+n])
            left -= n
            self.i += n
            if self.i==len(self.perm):
                self.perm=self.rng.permutation(self.active)
                self.i=0
        return np.concatenate(parts)
    def state_dict(self):
        return {"rng":self.rng.bit_generator.state,"perm":self.perm.copy(),"i":self.i}
    def load_state_dict(self,state):
        self.rng.bit_generator.state=state["rng"]
        self.perm=np.asarray(state["perm"],dtype=self.active.dtype)
        self.i=int(state["i"])
        if not 0<=self.i<len(self.perm):
            raise ValueError("invalid saved sampler cursor")

def atomic_torch_save(value,path):
    path=Path(path)
    temp=path.with_name(path.name+".tmp")
    torch.save(value,temp)
    temp.replace(path)

def write_json_atomic(path,value):
    path=Path(path)
    temp=path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(value,indent=2)+"\n")
    temp.replace(path)

def main(a):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    data = readbin(a.train)
    refit = a.refit_steps is not None
    valid = None if refit else readbin(a.valid)
    if a.batch<1 or a.epochs<1 or (refit and a.refit_steps<1):
        raise ValueError("invalid budget")
    if a.history_length not in (0,5,10,15):
        raise ValueError("history_length must be one of 0, 5, 10, 15")
    r = data["r"].astype(np.float64)
    w = weights(r,a.mode)
    active = np.flatnonzero(w>0)
    high = int((r>=2300).sum())
    if high==0 or len(active)==0 or not np.isfinite(w).all():
        raise ValueError("check coverage / weights")
    ess = w.sum()**2/(w@w)
    w = (w/w[active].mean()).astype("f4")
    mu,sd = moments(data)
    model = WDL(a.model_size,a.history_length)
    count = sum(p.numel() for p in model.parameters())
    expected=MODEL_SPECS[a.model_size][-1]
    if count!=expected:
        raise ValueError((a.model_size,count,expected))
    init = hashlib.sha256(b"".join(t.numpy().tobytes() for t in model.state_dict().values())).hexdigest()
    model.to(device)
    effective_batch=int(a.batch)
    batch_policy=getattr(a,"batch_policy","fixed")
    cpu_rng_after_init=torch.get_rng_state()
    cuda_rng_after_init=torch.cuda.get_rng_state(device).cpu() if device.type=="cuda" else None
    saved_meta_path=a.out/"meta.json"
    saved_meta=json.loads(saved_meta_path.read_text()) if getattr(a,"resume",False) and saved_meta_path.is_file() else {}
    batch_probe_performed=False
    if saved_meta.get("batch")==effective_batch and saved_meta.get("batch_policy")==batch_policy and saved_meta.get("micro_batch"):
        batch_plan={"microbatch":int(saved_meta["micro_batch"]),
            "accumulation_steps":int(saved_meta.get("gradient_accumulation",1)),
            "largest_safe_probe":int(saved_meta.get("largest_safe_probe",effective_batch)),
            "oom_retries":int(saved_meta.get("oom_retries",0))}
        batch_probe_performed=bool(saved_meta.get("batch_probe_performed",False))
    elif batch_policy=="oom_backoff":
        def probe(n):
            x=torch.zeros((n,16,7),device=device,dtype=torch.float32)
            logits=model(x)
            loss=logits.square().mean()
            loss.backward()
            del x,logits,loss
        batch_plan=select_microbatch(model,device,effective_batch,
            getattr(a,"max_probe_batch",262144),getattr(a,"min_micro_batch",64),probe)
        batch_probe_performed=True
        torch.set_rng_state(cpu_rng_after_init)
        if device.type=="cuda":torch.cuda.set_rng_state(cuda_rng_after_init,device)
    elif batch_policy=="fixed":
        batch_plan={"microbatch":effective_batch,"accumulation_steps":1,
                    "largest_safe_probe":effective_batch,"oom_retries":0}
    else:raise ValueError("batch_policy must be fixed or oom_backoff")
    micro_batch=int(batch_plan["microbatch"])
    accum_steps=int(batch_plan["accumulation_steps"])
    opt = torch.optim.AdamW(model.parameters(),lr=a.learning_rate,weight_decay=a.weight_decay,foreach=False)
    stream = BatchSampler(active,effective_batch,a.seed)
    steps = a.refit_steps if refit else a.epochs*math.ceil(len(data)/effective_batch)
    check = math.ceil(high/effective_batch)
    patience = 3*math.ceil(len(active)/effective_batch)
    meta = dict(model_id=a.model_id,mode=a.mode,model_size=a.model_size,
                history_length=a.history_length,seed=a.seed,init=init,params=count,
                active=len(active),N=len(data),ESS=float(ess),batch=effective_batch,
                micro_batch=micro_batch,gradient_accumulation=accum_steps,batch_policy=batch_policy,
                batch_probe_performed=batch_probe_performed,
                largest_safe_probe=int(batch_plan["largest_safe_probe"]),oom_retries=int(batch_plan["oom_retries"]),
                epochs=a.epochs,learning_rate=a.learning_rate,weight_decay=a.weight_decay,
                train_path=str(Path(a.train)),
                valid_path=str(Path(a.valid)) if a.valid else None,
                train_sha256=a.train_sha256,valid_sha256=a.valid_sha256,
                code_version=a.code_version,
                mu=mu.tolist(),sd=sd.tolist(),refit=refit)
    meta_path=a.out/"meta.json"
    latest_path=a.out/"latest.pt"
    complete_path=a.out/"completion.json"
    resume_state=None
    if a.out.exists():
        if not a.resume:
            raise FileExistsError("output exists; pass --resume to continue: "+str(a.out))
        existing_names={p.name for p in a.out.iterdir()}
        if not meta_path.exists() and existing_names.issubset({"ablation-status.json"}):
            write_json_atomic(meta_path,meta)
        if not meta_path.exists() or json.loads(meta_path.read_text())!=meta:
            raise ValueError("resume configuration does not match existing meta.json")
        if complete_path.exists():
            complete=json.loads(complete_path.read_text())
            if complete.get("status")=="complete" and complete.get("model_id")==a.model_id:
                print("already complete",a.out,flush=True)
                return 0
        if latest_path.exists():
            resume_state=torch.load(latest_path,map_location="cpu",weights_only=False)
            if resume_state.get("meta")!=meta:
                raise ValueError("latest checkpoint metadata mismatch")
        elif any((a.out/name).exists() for name in ("log.jsonl","model.pt","choice.json")):
            raise RuntimeError("partial output has artifacts but no resumable latest.pt")
    else:
        a.out.mkdir(parents=True)
        write_json_atomic(meta_path,meta)
    print(meta,flush=True)
    best = float("inf")
    picked = 0
    acc = 0.
    start = 0
    start_step=0
    best_step=0
    if resume_state is not None:
        model.load_state_dict(resume_state["model"])
        opt.load_state_dict(resume_state["optimizer"])
        stream.load_state_dict(resume_state["sampler"])
        start_step=int(resume_state["step"])
        best=float(resume_state["best"])
        picked=int(resume_state["picked"])
        best_step=int(resume_state["best_step"])
        acc=float(resume_state.get("acc",0.))
        start=int(resume_state.get("start",start_step))
        torch.set_rng_state(resume_state["torch_rng"])
        if device.type=="cuda" and resume_state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(resume_state["cuda_rng"],device)
        row=resume_state.get("row")
        log_path=a.out/"log.jsonl"
        last_logged=0
        if log_path.exists():
            lines=log_path.read_text().splitlines()
            if lines:
                last_logged=int(json.loads(lines[-1])["step"])
        if last_logged>start_step:
            raise RuntimeError("log.jsonl is ahead of latest.pt")
        if row is not None and last_logged<int(row["step"]):
            with log_path.open("a") as f:
                f.write(json.dumps(row)+"\n")
        if best_step==start_step and row is not None:
            atomic_torch_save({"model":model.state_dict(),"meta":meta,"record":row},a.out/"model.pt")
            write_json_atomic(a.out/"choice.json",row)
        print("resuming",a.model_id,"from step",start_step,flush=True)
    last_step=start_step
    resumed_stop=(not refit and start_step>0 and start_step-picked>=patience)
    first_step=steps+1 if resumed_stop else start_step+1
    for step in range(first_step,steps+1):
        ix = next(stream)
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss=torch.zeros((),device=device,dtype=torch.float32)
        for start in range(0,effective_batch,micro_batch):
            batch_ix=ix[start:start+micro_batch]
            part=data[batch_ix]
            x=features(part,mu,sd,device)
            y=torch.tensor(part["y"].copy(),device=device,dtype=torch.long)
            ww=torch.from_numpy(w[batch_ix]).to(device)
            loss=(F.cross_entropy(model(x),y,reduction="none")*ww).sum()/effective_batch
            loss.backward()
            step_loss+=loss.detach()
            del x,y,ww,loss
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        acc += float(step_loss.item())
        if step%check and step!=steps:
            continue
        score = None if refit else float(valid_loss(valid,predict(model,valid,mu,sd,device,micro_batch)))
        if score is not None and not math.isfinite(score):
            raise ValueError("invalid score")
        row = dict(step=step,train_loss=acc/(step-start),valid_ll=score,
                   passes=step*effective_batch/len(active))
        acc,start = 0.,step
        print(row,flush=True)
        improved=(refit and step==steps) or (not refit and score<best-1e-6)
        if improved:
            picked = step
            if not refit:
                best = score
            best_step=step
        latest={"model":model.state_dict(),"optimizer":opt.state_dict(),
                "sampler":stream.state_dict(),"torch_rng":torch.get_rng_state(),
                "cuda_rng":torch.cuda.get_rng_state(device).cpu() if device.type=="cuda" else None,
                "meta":meta,"step":step,"best":best,"picked":picked,
                "best_step":best_step,"acc":acc,"start":start,"row":row}
        # Save resumable state first, so an interrupted best-checkpoint write
        # can be repaired from latest.pt without replaying or losing progress.
        atomic_torch_save(latest,latest_path)
        if improved:
            atomic_torch_save({"model":model.state_dict(),"meta":meta,"record":row},a.out/"model.pt")
            write_json_atomic(a.out/"choice.json",row)
        with (a.out/"log.jsonl").open("a") as f:
            f.write(json.dumps(row)+"\n")
        last_step=step
        if not refit and step-picked>=patience:
            break
    complete={"status":"complete","model_id":a.model_id,"last_step":last_step,
              "best_step":best_step,"best_valid_ll":None if refit else best,
              "history_length":a.history_length,"model_size":a.model_size,"seed":a.seed}
    write_json_atomic(complete_path,complete)
    print("completed",json.dumps(complete),flush=True)

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=MODES)
    p.add_argument("train")
    p.add_argument("out",type=Path)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--seed",default=42,type=int)
    p.add_argument("--batch",default=1024,type=int)
    p.add_argument("--batch-policy",choices=("fixed","oom_backoff"),default="fixed")
    p.add_argument("--max-probe-batch",default=262144,type=int)
    p.add_argument("--min-micro-batch",default=64,type=int)
    p.add_argument("--epochs",default=20,type=int)
    p.add_argument("--learning-rate",default=3e-4,type=float)
    p.add_argument("--weight-decay",default=.01,type=float)
    p.add_argument("--model-size",choices=tuple(MODEL_SPECS),default="full")
    p.add_argument("--history-length",choices=(0,5,10,15),default=15,type=int)
    p.add_argument("--model-id",default="legacy")
    p.add_argument("--train-sha256",default="")
    p.add_argument("--valid-sha256",default="")
    p.add_argument("--code-version",default="")
    p.add_argument("--resume",action="store_true")
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--valid")
    m.add_argument("--refit-steps",type=int)
    main(p.parse_args())
