"""AR3 decoder-only, three-token-per-game WDL training entry point.

AR3 is a separate model family. It reads the existing packed datasets and
writes new checkpoints below `runs/ar3_seed42/` without touching legacy runs.
"""
import argparse
import hashlib
import json
import math
import os
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data_processing.pack import ROW,readbin
from models.weighting import weights
from evaluation.score import score as write_score
from train_transformer.batch_policy import select_microbatch

ROOT=Path(__file__).resolve().parents[2]
RUNS=ROOT/"runs/ar3_seed42"
CONFIG_DIR=ROOT/"train_transformer/M_N_model/configs"
QUEUE_CONFIG=CONFIG_DIR/"queue_seed42.json"
SEED=42
WEIGHT_CODES={"U":"uniform","L":"linear","E":"exp","C":"cut2300"}


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest()


def atomic_json(path,value):
    path=Path(path);tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,indent=2,default=str)+"\n")
    os.replace(tmp,path)


class BatchSampler:
    """Seeded cyclic sampler matching the legacy fit.py behavior."""
    def __init__(self,active,batch,seed):
        self.active=np.asarray(active,dtype=np.int64);self.batch=int(batch)
        self.rng=np.random.default_rng(seed);self.perm=self.rng.permutation(self.active);self.i=0
    def __next__(self):
        parts=[];left=self.batch
        while left:
            n=min(left,len(self.perm)-self.i)
            parts.append(self.perm[self.i:self.i+n]);left-=n;self.i+=n
            if self.i==len(self.perm):self.perm=self.rng.permutation(self.active);self.i=0
        return np.concatenate(parts)
    def state_dict(self):return {"rng":self.rng.bit_generator.state,"perm":self.perm.copy(),"i":self.i}
    def load_state_dict(self,state):
        self.rng.bit_generator.state=state["rng"]
        self.perm=np.asarray(state["perm"],dtype=np.int64);self.i=int(state["i"])
        if not 0<=self.i<len(self.perm):raise ValueError("invalid sampler cursor")


class AR3WDL(nn.Module):
    """Causal decoder over history [diff, mean, result] and target [diff, mean]."""
    def __init__(self,width=64,layers=3,heads=4,ffn=256,dropout=.1,history_length=15):
        super().__init__()
        if history_length not in (0,5,10,15):raise ValueError("history length must be 0, 5, 10, or 15")
        self.history_length=int(history_length);self.sequence_length=3*self.history_length+2
        self.diff_projection=nn.Linear(1,width)
        self.mean_projection=nn.Linear(1,width)
        self.result_embedding=nn.Embedding(3,width)
        self.position=nn.Parameter(torch.randn(1,47,width)*.02)
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(width,heads,ffn,dropout=dropout,
            activation="gelu",batch_first=True,norm_first=True) for _ in range(layers)])
        self.norm=nn.LayerNorm(width);self.head=nn.Linear(width,3)

    def token_embeddings(self,diff,mean,result):
        h=self.history_length
        if diff.ndim!=2 or mean.shape!=diff.shape or diff.shape[1]!=h+1:
            raise ValueError("diff/mean must have shape [batch, history+1]")
        if result.shape!=(len(diff),h):raise ValueError("result contains historical outcomes only")
        d=self.diff_projection(diff.unsqueeze(-1));m=self.mean_projection(mean.unsqueeze(-1))
        if h:
            r=self.result_embedding(result.long())
            history=torch.stack((d[:,:h],m[:,:h],r),dim=2).reshape(len(diff),3*h,-1)
        else:
            history=d.new_empty((len(diff),0,d.shape[-1]))
        target=torch.stack((d[:,h],m[:,h]),dim=1)
        return torch.cat((history,target),dim=1)

    def encode(self,diff,mean,result):
        tokens=self.token_embeddings(diff,mean,result)
        if tokens.shape[1]!=self.sequence_length:raise ValueError("AR3 token count mismatch")
        x=tokens+self.position[:,-self.sequence_length:,:]
        causal=torch.triu(torch.ones(self.sequence_length,self.sequence_length,
            dtype=torch.bool,device=x.device),diagonal=1)
        for layer in self.blocks:x=layer(x,src_mask=causal)
        return self.norm(x)

    def forward(self,diff,mean,result):
        # Last input position is mean_16. result_16 is never an input token.
        return self.head(self.encode(diff,mean,result)[:,-1])


def model_config_path(model_id,explicit=None):
    if explicit is not None:
        p=Path(explicit)
        return p if p.is_absolute() else ROOT/p
    if len(model_id)<3 or model_id[0] not in ("M","N") or model_id[-1] not in WEIGHT_CODES:
        raise ValueError("M/N model ID must be M/N + history + U/L/E/C")
    try:h=int(model_id[1:-1])
    except ValueError as exc:raise ValueError("bad history length in "+model_id) from exc
    return CONFIG_DIR/f"{model_id[0]}_{h}_{model_id[-1]}.json"


def load_model_config(model_id,explicit=None):
    path=model_config_path(model_id,explicit)
    config=json.loads(path.read_text())
    if config.get("model_id")!=model_id or config.get("seed")!=SEED:
        raise ValueError("per-model config ID/seed mismatch: "+str(path))
    if config.get("series") not in ("M","N") or config.get("weight_code") not in WEIGHT_CODES:
        raise ValueError("invalid M/N model family or weight code: "+str(path))
    if f"{config['series']}{config['history_length']}{config['weight_code']}"!=model_id:
        raise ValueError("config fields do not match model ID: "+str(path))
    return path,config


def _validate_pack(data,expected_views,name):
    if len(data)!=expected_views:raise ValueError(f"{name}: expected {expected_views} views, got {len(data)}")
    keys=np.rec.fromarrays([data["g"],data["side"]],names="g,side")
    if len(np.unique(keys))!=len(data):raise ValueError(name+": duplicate (game, side) keys")
    for start in range(0,len(data),65536):
        q=data["x"][start:start+65536]
        if not np.isfinite(q).all():raise ValueError(name+": non-finite input")
        if q[:,15,2:5].any():raise ValueError(name+": target result is not masked")
        hist=q[:,:15,2:5]
        if not np.isin(hist,[0,1]).all() or not np.equal(hist.sum(-1),1).all():
            raise ValueError(name+": historical results are not one-hot")
        r=data["r"][start:start+len(q)]
        if not np.array_equal(q[:,15,1]+q[:,15,0]*.5,r):raise ValueError(name+": rating mismatch")
        if not np.isin(data["y"][start:start+len(q)],[0,1,2]).all():raise ValueError(name+": bad labels")


def _moments(data):
    total=np.zeros(2,dtype=np.float64);squares=np.zeros(2,dtype=np.float64)
    for start in range(0,len(data),65536):
        q=data["x"][start:start+65536,15,:2].astype(np.float64)
        total+=q.sum(0);squares+=(q*q).sum(0)
    mu=total/len(data);sd=np.sqrt(np.maximum(squares/len(data)-mu*mu,0));sd[sd<1e-6]=1
    return mu.astype("f4"),sd.astype("f4")


def prepare():
    model_configs={}
    for path in sorted(CONFIG_DIR.glob("[MN]_*.json")):
        if path.name=="queue_seed42.json":continue
        cfg=json.loads(path.read_text());model_id=cfg.get("model_id")
        if not model_id or model_id in model_configs:raise ValueError("missing or duplicate model_id: "+str(path))
        load_model_config(model_id,path);model_configs[model_id]=(path,cfg)
    expected={f"{s}{h}{w}" for s in "MN" for h in (15,10,5,0) for w in WEIGHT_CODES}
    if set(model_configs)!=expected:
        raise ValueError(f"M/N model config set differs: missing={sorted(expected-set(model_configs))} extra={sorted(set(model_configs)-expected)}")
    result={"config_sha256_by_model":{m:sha256(p) for m,(p,_) in model_configs.items()},
        "code_sha256":sha256(Path(__file__)),"seed":SEED,"series":{}}
    for series in "MN":
        cfg=model_configs[f"{series}15U"][1]
        data_cfg=cfg["data"];arch=cfg["architecture"];train_cfg=cfg["training"]
        for h in (15,10,5,0):
            for code in WEIGHT_CODES:
                other=model_configs[f"{series}{h}{code}"][1]
                if other["data"]!=data_cfg or other["architecture"]!=arch:
                    raise ValueError(series+": model data/architecture configs disagree")
                if other["training"]["effective_batch_size"]!=train_cfg["effective_batch_size"] or other["training"]["epochs"]!=train_cfg["epochs"]:
                    raise ValueError(series+": model effective batch/epoch configs disagree")
        train=ROOT/data_cfg["train"];valid=ROOT/data_cfg["selection_validation"]
        if not train.is_file() or not valid.is_file():raise FileNotFoundError((train,valid))
        tr=readbin(train);va=readbin(valid)
        _validate_pack(tr,int(data_cfg["train_views"]),series+" train")
        _validate_pack(va,int(data_cfg["validation_views"]),series+" selection valid")
        if np.intersect1d(np.unique(tr["g"]),np.unique(va["g"])).size:
            raise ValueError(series+": training/selection target IDs overlap")
        mu,sd=_moments(tr);games=int(np.unique(va["g"]).size)
        if games!=int(data_cfg["validation_games"]):raise ValueError(series+": selection game count mismatch")
        result["series"][series]={"train_path":str(train.relative_to(ROOT)),
            "validation_path":str(valid.relative_to(ROOT)),"train_views":len(tr),"validation_views":len(va),
            "validation_games":games,"train_sha256":sha256(train),"validation_sha256":sha256(valid),
            "mu":mu.tolist(),"sd":sd.tolist()}
    RUNS.mkdir(parents=True,exist_ok=True);cache=RUNS/"normalization.json"
    if cache.exists():
        old=json.loads(cache.read_text())
        if old.get("series")!=result["series"]:
            raise ValueError("M/N normalization cache data hashes/moments differ from per-model configs")
        old_hashes=old.get("config_sha256_by_model")
        if old_hashes is not None and old_hashes!=result["config_sha256_by_model"]:
            raise ValueError("M/N normalization cache per-model config hashes differ")
        if old_hashes is None:
            atomic_json(cache,result)
        elif old.get("code_sha256")!=result["code_sha256"]:
            atomic_json(cache,result)
    else:atomic_json(cache,result)
    print(json.dumps(result,indent=2),flush=True)
    return result


def normalize_batch(rows,history_length,mu,sd):
    q=rows["x"][:,15-history_length:16,:]
    diff=(q[:,:,0].astype(np.float32)-mu[0])/sd[0]
    mean=(q[:,:,1].astype(np.float32)-mu[1])/sd[1]
    outcome=q[:,:history_length,2:5].argmax(-1).astype(np.int64)
    return diff,mean,outcome


@torch.no_grad()
def predict_records(model,data,mu,sd,device,batch=1024):
    model.eval();out=[]
    for start in range(0,len(data),batch):
        d,m,r=normalize_batch(data[start:start+batch],model.history_length,mu,sd)
        z=model(torch.from_numpy(d).to(device),torch.from_numpy(m).to(device),torch.from_numpy(r).to(device))
        out.append(torch.softmax(z,dim=1).cpu().double().numpy())
    return np.concatenate(out)


def _valid_loss(p,data):
    nll=-np.log(p[np.arange(len(p)),data["y"]].clip(1e-15,1))
    _,inverse,count=np.unique(data["g"],return_inverse=True,return_counts=True)
    return float((nll/count[inverse]).sum()/len(count))


def _atomic_torch_save(value,path):
    path=Path(path);tmp=path.with_name(path.name+".tmp")
    torch.save(value,tmp);os.replace(tmp,path)


def _archive_partial(path):
    path=Path(path)
    if path.exists():path.rename(path.with_name(path.name+".incomplete."+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")))


def _done(out,model_id,config_hash):
    try:
        meta=json.loads((out/"meta.json").read_text())
        done=json.loads((out/"training_complete.json").read_text())
        summary=json.loads((out/"selection_scores/summary.json").read_text())
        return done.get("status")=="complete" and done.get("model_id")==model_id and \
            done.get("config_sha256")==config_hash and meta.get("config_sha256")==config_hash and \
            summary.get("views",0)>0
    except (OSError,ValueError,TypeError):return False


def fit_model(model_id,config_path=None,device="cpu",resume=True):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    device=torch.device(device)
    if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable")
    config_path,config=load_model_config(model_id,config_path)
    config_hash=sha256(config_path)
    assignments_path=RUNS/"gpu_assignments.json"
    if assignments_path.is_file():
        assigned=json.loads(assignments_path.read_text()).get("models",{}).get(model_id)
        actual=os.environ.get("AR3_GPU_UUID","")
        if assigned and actual!=assigned:
            if _done(RUNS/model_id,model_id,config_hash):
                print("already complete",model_id,flush=True);return
            print("ASSIGNED_ELSEWHERE",model_id,"assigned_uuid",assigned,"this_uuid",actual or "unset",flush=True)
            return
    cache_path=RUNS/"normalization.json"
    if not cache_path.is_file():prepare()
    cache=json.loads(cache_path.read_text())
    if cache.get("config_sha256_by_model",{}).get(model_id)!=config_hash:
        cache=prepare()
    if cache.get("config_sha256_by_model",{}).get(model_id)!=config_hash:
        raise ValueError(model_id+": normalization cache does not match its per-model config")
    series=config["series"];h=int(config["history_length"]);mode=config["weight_mode"]
    arch=config["architecture"];training=config["training"];info=cache["series"][series]
    train=readbin(ROOT/info["train_path"]);valid=readbin(ROOT/info["validation_path"])
    out=RUNS/model_id;out.mkdir(parents=True,exist_ok=True)
    model_config=out/"config.json"
    if model_config.exists() and json.loads(model_config.read_text())!=config:
        raise ValueError(model_id+": saved per-model config differs")
    atomic_json(model_config,config)
    if _done(out,model_id,config_hash):
        print("already complete",model_id,flush=True);return
    if not resume and any((out/n).exists() for n in ("latest.pt","model.pt","log.jsonl")):
        raise FileExistsError(model_id+": existing AR3 output; resume is required")

    effective_batch=int(training["effective_batch_size"])
    existing_meta=json.loads((out/"meta.json").read_text()) if (out/"meta.json").exists() else {}
    batch_probe_performed=False
    if existing_meta and existing_meta.get("config_sha256")==config_hash and existing_meta.get("micro_batch"):
        batch_plan={"microbatch":int(existing_meta["micro_batch"]),
            "accumulation_steps":int(existing_meta.get("gradient_accumulation",1)),
            "largest_safe_probe":int(existing_meta.get("largest_safe_probe",effective_batch)),
            "oom_retries":int(existing_meta.get("oom_retries",0))}
        batch_probe_performed=bool(existing_meta.get("batch_probe_performed",False))
    else:
        batch_policy=training.get("batch_policy",{})
        batch_plan={"microbatch":effective_batch,"accumulation_steps":1,
            "largest_safe_probe":effective_batch,"oom_retries":0}
        if batch_policy.get("name")=="oom_backoff" and device.type=="cuda":
            torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
            probe_model=AR3WDL(int(arch["width"]),int(arch["layers"]),int(arch["heads"]),
                int(arch["ffn"]),float(arch["dropout"]),h).to(device)
            def probe(n):
                probe_model.train()
                d=torch.zeros((n,h+1),device=device,dtype=torch.float32)
                m=torch.zeros_like(d)
                r=torch.zeros((n,h),device=device,dtype=torch.long)
                z=probe_model(d,m,r);loss=z.square().mean();loss.backward()
                del d,m,r,z,loss
            # Construction and the probe must not change the seed-42 dropout stream.
            rng_cpu=torch.get_rng_state();rng_cuda=torch.cuda.get_rng_state(device).cpu()
            batch_plan=select_microbatch(probe_model,device,effective_batch,
                int(batch_policy["max_probe_batch"]),int(batch_policy["min_micro_batch"]),probe)
            batch_probe_performed=True
            del probe_model;torch.cuda.empty_cache()
            torch.set_rng_state(rng_cpu);torch.cuda.set_rng_state(rng_cuda,device)
            print("OOM_BATCH_POLICY",model_id,batch_plan,flush=True)
    micro_batch=int(batch_plan["microbatch"]);accum_steps=int(batch_plan["accumulation_steps"])

    meta={"model_id":model_id,"series":series,"legacy_series":config["legacy_series"],"history_length":h,
        "weight_mode":mode,"weight_code":config["weight_code"],"seed":SEED,
        "architecture":"AR3 decoder-only, diff/mean/result tokens",
        "width":int(arch["width"]),"layers":int(arch["layers"]),"heads":int(arch["heads"]),"ffn":int(arch["ffn"]),
        "dropout":float(arch["dropout"]),"params":int(arch["parameters"]),"sequence_length":3*h+2,
        "train_views":len(train),"validation_views":len(valid),"train_sha256":info["train_sha256"],
        "validation_sha256":info["validation_sha256"],"config_sha256":config_hash,
        "code_sha256":sha256(Path(__file__)),"mu":info["mu"],"sd":info["sd"],
        "batch":effective_batch,"effective_batch_size":effective_batch,"micro_batch":micro_batch,
        "gradient_accumulation":accum_steps,"batch_policy":training.get("batch_policy",{}),
        "batch_probe_performed":batch_probe_performed,
        "largest_safe_probe":int(batch_plan["largest_safe_probe"]),"oom_retries":int(batch_plan["oom_retries"]),
        "epochs":int(training["epochs"]),"learning_rate":float(training["learning_rate"]),
        "weight_decay":float(training["weight_decay"]),"device":str(device),
        "physical_gpu_uuid":os.environ.get("AR3_GPU_UUID","")}
    if (out/"meta.json").exists():
        old=json.loads((out/"meta.json").read_text())
        if any(old.get(k)!=v for k,v in meta.items() if k!="code_sha256"):
            raise ValueError(model_id+": checkpoint config differs")
    else:atomic_json(out/"meta.json",meta)
    torch.manual_seed(SEED)
    if device.type=="cuda":torch.cuda.manual_seed_all(SEED)
    model=AR3WDL(int(arch["width"]),int(arch["layers"]),int(arch["heads"]),
        int(arch["ffn"]),float(arch["dropout"]),h).to(device)
    count=sum(p.numel() for p in model.parameters())
    if count!=int(arch["parameters"]):raise ValueError(f"{model_id}: expected {arch['parameters']} params, got {count}")
    optimizer=torch.optim.AdamW(model.parameters(),lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),foreach=False)
    ratings=train["r"].astype(np.float64);raw_w=weights(ratings,mode);active=np.flatnonzero(raw_w>0)
    if not len(active):raise ValueError(model_id+": no active training views")
    sample_w=(raw_w/raw_w[active].mean()).astype(np.float32)
    steps=int(training["epochs"])*math.ceil(len(train)/effective_batch)
    high=int((ratings>=2300).sum());check=max(1,math.ceil(high/effective_batch))
    patience=3*math.ceil(len(active)/effective_batch)
    sampler=BatchSampler(active,effective_batch,SEED)
    best=math.inf;picked=0;best_step=0;start_step=0;interval_start=0;loss_acc=0.
    latest=out/"latest.pt";best_path=out/"model.pt";log=out/"log.jsonl"
    if resume and latest.exists():
        state=torch.load(latest,map_location="cpu",weights_only=False)
        saved_meta=state.get("meta",{})
        if any(saved_meta.get(k)!=v for k,v in meta.items() if k!="code_sha256"):
            raise ValueError(model_id+": AR3 resume metadata mismatch")
        model.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"])
        sampler.load_state_dict(state["sampler"]);start_step=int(state["step"])
        best=float(state["best"]);picked=int(state["picked"]);best_step=int(state["best_step"])
        interval_start=int(state["interval_start"]);loss_acc=float(state.get("loss_acc",0.))
        torch.set_rng_state(state["torch_rng"])
        if device.type=="cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(state["cuda_rng"],torch.device(device))
        if not best_path.exists() and start_step==best_step:
            _atomic_torch_save({"model":model.state_dict(),"meta":meta,
                "record":{"step":best_step,"valid_ll":best}},best_path)
        logged=0
        if log.exists():
            with log.open("r",encoding="utf-8") as f:
                for line in f:
                    if line.strip():logged=int(json.loads(line)["step"])
        if logged>start_step:raise RuntimeError(model_id+": log is ahead of checkpoint")
        if logged<start_step and state.get("record") is not None:
            with log.open("a",encoding="utf-8") as f:f.write(json.dumps(state["record"])+"\n")
        print("resuming",model_id,"from step",start_step,flush=True)
    first=steps+1 if start_step and start_step-picked>=patience else start_step+1
    for step in range(first,steps+1):
        idx=next(sampler);model.train();optimizer.zero_grad(set_to_none=True)
        step_loss=torch.zeros((),device=device,dtype=torch.float32)
        for offset in range(0,effective_batch,micro_batch):
            batch_idx=idx[offset:offset+micro_batch]
            d,m,r=normalize_batch(train[batch_idx],h,np.asarray(info["mu"],np.float32),np.asarray(info["sd"],np.float32))
            device_d=torch.from_numpy(d).to(device);device_m=torch.from_numpy(m).to(device);device_r=torch.from_numpy(r).to(device)
            target=torch.as_tensor(train["y"][batch_idx].copy(),device=device,dtype=torch.long)
            sw=torch.as_tensor(sample_w[batch_idx],device=device,dtype=torch.float32)
            loss=(F.cross_entropy(model(device_d,device_m,device_r),target,reduction="none")*sw).sum()/effective_batch
            loss.backward();step_loss+=loss.detach()
            del device_d,device_m,device_r,target,sw,loss
        nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True);optimizer.step()
        loss_acc+=float(step_loss.item())
        if step%check and step!=steps:continue
        p=predict_records(model,valid,np.asarray(info["mu"],np.float32),np.asarray(info["sd"],np.float32),device,micro_batch)
        score=_valid_loss(p,valid);record={"step":step,"train_loss":loss_acc/max(1,step-interval_start),
            "valid_ll":score,"passes":step*effective_batch/len(active)}
        loss_acc=0.;interval_start=step;improved=score<best-1e-6
        if improved:best=score;picked=step;best_step=step
        state={"model":model.state_dict(),"optimizer":optimizer.state_dict(),"sampler":sampler.state_dict(),
            "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(device).cpu()
                if device.type=="cuda" else None,"meta":meta,"step":step,"best":best,
            "picked":picked,"best_step":best_step,"interval_start":interval_start,"loss_acc":loss_acc,
            "record":record}
        _atomic_torch_save(state,latest)
        if improved:_atomic_torch_save({"model":model.state_dict(),"meta":meta,"record":record},best_path)
        with log.open("a",encoding="utf-8") as f:f.write(json.dumps(record)+"\n")
        atomic_json(out/"progress.json",record);print(model_id,record,flush=True)
        if step-picked>=patience:break
    if not best_path.is_file():raise RuntimeError(model_id+": best checkpoint missing")
    meta.update({"best_step":best_step,"best_validation_log_loss":float(best),"active_views":int(len(active))})
    atomic_json(out/"meta.json",meta)
    model_ck=torch.load(best_path,map_location="cpu",weights_only=True)
    best_model=AR3WDL(spec["width"],spec["layers"],spec["heads"],spec["ffn"],spec["dropout"],h)
    best_model.load_state_dict(model_ck["model"]);best_model.to(device).eval()
    p=predict_records(best_model,valid,np.asarray(info["mu"],np.float32),np.asarray(info["sd"],np.float32),device,micro_batch)
    score_dir=out/"selection_scores";_archive_partial(score_dir);write_score(valid,p,score_dir)
    atomic_json(out/"training_complete.json",{"status":"complete","model_id":model_id,"seed":SEED,
        "best_step":best_step,"best_valid_ll":float(best),"config_sha256":config_hash,
        "code_sha256":sha256(Path(__file__)),
        "games":int(json.loads((score_dir/"summary.json").read_text())["games"]),
        "views":int(json.loads((score_dir/"summary.json").read_text())["views"])})
    print("COMPLETE",model_id,"best_step",best_step,"valid_ll",best,flush=True)


def self_test(device="cpu"):
    torch.set_num_threads(1);torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED);batch=4
    for history,width,ffn,expected in ((15,64,256,153731),(10,64,256,153731),(5,64,256,153731),(0,64,256,153731),
        (15,32,128,40003),(10,32,128,40003),(5,32,128,40003),(0,32,128,40003)):
        model=AR3WDL(width,3,4,ffn,.1,history).to(device).eval()
        if sum(p.numel() for p in model.parameters())!=expected:raise AssertionError("parameter count")
        raw=np.zeros(batch,dtype=ROW)
        raw["x"][:,:15,2]=1
        raw["x"][:,15,0]=rng.normal(size=batch);raw["x"][:,15,1]=rng.normal(size=batch)
        raw["x"][:,15,5]=180;raw["x"][:,15,6]=0
        mu=np.array([0.,0.],dtype=np.float32);sd=np.ones(2,dtype=np.float32)
        diff_np,mean_np,result_np=normalize_batch(raw,history,mu,sd)
        diff=torch.from_numpy(diff_np).to(device);mean=torch.from_numpy(mean_np).to(device)
        result=torch.from_numpy(result_np).to(device)
        changed_raw=raw.copy()
        changed_raw["x"][:,:,5:7]=rng.normal(size=changed_raw["x"][:,:,5:7].shape)*10000
        changed_raw["x"][:,15,2:5]=np.eye(3)[rng.integers(0,3,size=batch)]
        changed_raw["y"]=rng.integers(0,3,size=batch)
        if history<15:changed_raw["x"][:,:15-history,:5]=rng.normal(size=changed_raw["x"][:,:15-history,:5].shape)
        changed_d,changed_m,changed_r=normalize_batch(changed_raw,history,mu,sd)
        if not (np.array_equal(diff_np,changed_d) and np.array_equal(mean_np,changed_m)
            and np.array_equal(result_np,changed_r)):
            raise AssertionError("time, removed history, or target label affected AR3 inputs")
        tokens=model.token_embeddings(diff,mean,result)
        if tokens.shape!=(batch,3*history+2,width):raise AssertionError("token sequence length/order")
        with torch.no_grad():
            d_proj=model.diff_projection(diff.unsqueeze(-1));m_proj=model.mean_projection(mean.unsqueeze(-1))
            r_proj=model.result_embedding(result)
            for i in range(history):
                if not torch.equal(tokens[:,3*i,:],d_proj[:,i,:]):raise AssertionError("diff token order")
                if not torch.equal(tokens[:,3*i+1,:],m_proj[:,i,:]):raise AssertionError("mean token order")
                if not torch.equal(tokens[:,3*i+2,:],r_proj[:,i,:]):raise AssertionError("result token order")
            if not torch.equal(tokens[:,-2,:],d_proj[:,-1,:]):raise AssertionError("target diff order")
            if not torch.equal(tokens[:,-1,:],m_proj[:,-1,:]):raise AssertionError("target mean order")
        logits=model(diff,mean,result)
        if logits.shape!=(batch,3):raise AssertionError("output shape")
        F.cross_entropy(logits,torch.arange(batch,device=device)%3).backward()
        with torch.no_grad():
            base=model.encode(diff,mean,result)
            later=mean.clone();later[:,-1]+=1
            changed=model.encode(diff,later,result)
            if not torch.allclose(base[:,:-1],changed[:,:-1],atol=1e-6,rtol=0):
                raise AssertionError("causal mask permits future-to-past attention")
    model=AR3WDL(32,3,4,128,.1,0).eval();d=torch.randn(2,1);m=torch.randn(2,1);r=torch.empty(2,0,dtype=torch.long)
    with torch.no_grad():before=model(d,m,r)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"ar3.pt";torch.save(model.state_dict(),path)
        restored=AR3WDL(32,3,4,128,.1,0).eval();restored.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        with torch.no_grad():after=restored(d,m,r)
    if not torch.equal(before,after):raise AssertionError("checkpoint round-trip")
    print("PASS: AR3 lengths 47/32/17/2, parameters, causal mask, target-label isolation, forward/backward and checkpoint I/O",flush=True)


def status():
    config=json.loads(QUEUE_CONFIG.read_text());rows=[]
    assignments_path=RUNS/"gpu_assignments.json"
    assignment_doc=json.loads(assignments_path.read_text()) if assignments_path.is_file() else {}
    card_assignments=assignment_doc.get("card_slots",{})
    failures=set()
    failure_path=ROOT/"logs/ar3_seed42/failures.tsv"
    if failure_path.exists():
        failures={line.split("\t")[1] for line in failure_path.read_text().splitlines() if "\t" in line}
    for slot,ids in config["queues_by_card"].items():
        for model_id in ids:
            out=RUNS/model_id
            try:
                done=json.loads((out/"training_complete.json").read_text())
                state="complete" if done.get("status")=="complete" else str(done.get("status"))
                step=done.get("best_step");valid_ll=done.get("best_valid_ll")
            except (OSError,ValueError):
                try:
                    progress=json.loads((out/"progress.json").read_text())
                    state="running";step=progress.get("step");valid_ll=progress.get("valid_ll")
                except (OSError,ValueError):
                    if model_id in failures:
                        state="failed";step=None;valid_ll=None
                    elif (out/"meta.json").exists() or (out/"latest.pt").exists():
                        state="running";step=None;valid_ll=None
                    elif (RUNS/f"card_{slot}.queue_complete").exists():
                        state="missing";step=None;valid_ll=None
                    else:
                        state="pending";step=None;valid_ll=None
            rows.append({"card":card_assignments.get(model_id,slot),"model_id":model_id,"status":state,"best_step":step,"best_valid_ll":valid_ll})
    counts={state:sum(r["status"]==state for r in rows)
        for state in ("complete","running","pending","failed","missing")}
    print(json.dumps({"experiment":"AR3 seed 42","models":len(rows),"counts":counts,"rows":rows},indent=2),flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("prepare","self-test","fit","status"))
    parser.add_argument("model_id",nargs="?")
    parser.add_argument("--config",type=Path,default=None,help="per-model M/N JSON; defaults from model ID")
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.command=="prepare":prepare()
    elif args.command=="self-test":self_test(args.device)
    elif args.command=="status":status()
    else:
        if not args.model_id:parser.error("fit requires a model ID")
        fit_model(args.model_id,args.config,args.device,args.resume)


if __name__=="__main__":main()
