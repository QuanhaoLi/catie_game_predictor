"""One independent process per GPU. This entry point never opens a test file."""
import argparse, hashlib, json, math, os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from data_processing.pack import readbin

CONT = [0,1,5,6]
MODES = ("uniform","linear","exp","cut2300")
MODEL_SPECS = {
    "full": (64,4,256,3,151811),
    "pilot_40k": (32,4,128,3,39043),
}

class WDL(nn.Module):
    def __init__(self,model_size="full"):
        super().__init__()
        if model_size not in MODEL_SPECS:
            raise ValueError("unknown model size "+str(model_size))
        width,heads,hidden,layers,_=MODEL_SPECS[model_size]
        self.model_size=model_size
        self.proj = nn.Linear(7,width)
        self.pos = nn.Parameter(torch.randn(1,16,width)*0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width,heads,hidden,dropout=0.1,activation="gelu",
                                       batch_first=True,norm_first=True)
            for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width,3)
    def forward(self,x):
        h = self.proj(x)+self.pos
        for layer in self.blocks:
            h = layer(h)
        return self.head(self.norm(h[:,-1]))

def weights(r,mode):
    if mode=="uniform": return np.ones_like(r)
    if mode=="linear": return r/2000
    if mode=="exp": return np.exp2((r-2000)/500)
    if mode=="cut2300": return (r>=2300).astype(float)
    raise ValueError(mode)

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

def sampler(active,batch,seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(active)
    i = 0
    while True:
        parts = []
        left = batch
        while left:
            n = min(left,len(perm)-i)
            parts.append(perm[i:i+n])
            left -= n
            i += n
            if i==len(perm):
                perm = rng.permutation(active)
                i = 0
        yield np.concatenate(parts)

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
    r = data["r"].astype(np.float64)
    w = weights(r,a.mode)
    active = np.flatnonzero(w>0)
    high = int((r>=2300).sum())
    if high==0 or len(active)==0 or not np.isfinite(w).all():
        raise ValueError("check coverage / weights")
    ess = w.sum()**2/(w@w)
    w = (w/w[active].mean()).astype("f4")
    mu,sd = moments(data)
    model = WDL(a.model_size)
    count = sum(p.numel() for p in model.parameters())
    expected=MODEL_SPECS[a.model_size][-1]
    if count!=expected:
        raise ValueError((a.model_size,count,expected))
    init = hashlib.sha256(b"".join(t.numpy().tobytes() for t in model.state_dict().values())).hexdigest()
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01,foreach=False)
    stream = sampler(active,a.batch,a.seed)
    steps = a.refit_steps if refit else a.epochs*math.ceil(len(data)/a.batch)
    check = math.ceil(high/a.batch)
    patience = 3*math.ceil(len(active)/a.batch)
    meta = dict(mode=a.mode,model_size=a.model_size,seed=a.seed,init=init,params=count,active=len(active),N=len(data),
                ESS=float(ess),batch=a.batch,mu=mu.tolist(),sd=sd.tolist(),refit=refit)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"meta.json").write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)
    best = float("inf")
    picked = 0
    acc = 0.
    start = 0
    for step in range(1,steps+1):
        ix = next(stream)
        part = data[ix]
        x = features(part,mu,sd,device)
        y = torch.tensor(part["y"].copy(),device=device,dtype=torch.long)
        ww = torch.from_numpy(w[ix]).to(device)
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = (F.cross_entropy(model(x),y,reduction="none")*ww).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        acc += loss.item()
        if step%check and step!=steps:
            continue
        score = None if refit else float(valid_loss(valid,predict(model,valid,mu,sd,device,a.batch)))
        if score is not None and not math.isfinite(score):
            raise ValueError("invalid score")
        row = dict(step=step,train_loss=acc/(step-start),valid_ll=score,
                   passes=step*a.batch/len(active))
        acc,start = 0.,step
        with open(a.out/"log.jsonl","a") as f:
            f.write(json.dumps(row)+"\n")
        print(row,flush=True)
        if (refit and step==steps) or (not refit and score<best-1e-6):
            picked = step
            if not refit:
                best = score
            temp = a.out/"model.tmp"
            torch.save({"model":model.state_dict(),"meta":meta,"record":row},temp)
            temp.replace(a.out/"model.pt")
            (a.out/"choice.json").write_text(json.dumps(row))
        if not refit and step-picked>=patience:
            break

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=MODES)
    p.add_argument("train")
    p.add_argument("out",type=Path)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--seed",default=42,type=int)
    p.add_argument("--batch",default=1024,type=int)
    p.add_argument("--epochs",default=20,type=int)
    p.add_argument("--model-size",choices=tuple(MODEL_SPECS),default="full")
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--valid")
    m.add_argument("--refit-steps",type=int)
    main(p.parse_args())
