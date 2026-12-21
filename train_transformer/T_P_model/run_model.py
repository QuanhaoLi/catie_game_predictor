"""Run one legacy T/P Transformer model from its family-local JSON config."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from train_transformer.T_P_model.fit import main as fit_main

ROOT=Path(__file__).resolve().parents[2]


def _sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):h.update(block)
    return h.hexdigest()


def build_args(config_path,device="cpu",resume=False,refit_steps=None,code_version=None):
    config_path=Path(config_path).expanduser()
    if not config_path.is_absolute():config_path=ROOT/config_path
    config=json.loads(config_path.read_text())
    model_id=config["model_id"]
    series=config["series"]
    if series not in ("T","P") or model_id[0]!=series:
        raise ValueError("T/P per-model config ID/series mismatch")
    arch=config["architecture"];data=config["data"];training=config["training"]
    paths=(Path(__file__).with_name("fit.py"),Path(__file__).with_name("model.py"),
           ROOT/"train_transformer/batch_policy.py",config_path)
    if code_version is None:
        digest=hashlib.sha256()
        for path in paths:digest.update(str(path.relative_to(ROOT)).encode());digest.update(path.read_bytes())
        code_version=digest.hexdigest()
    policy=training.get("batch_policy",{})
    train_path=ROOT/data["train"];valid_path=ROOT/data["selection_validation"]
    args=SimpleNamespace(mode=config["weight_mode"],train=str(train_path),
        out=ROOT/config["output_dir"],device=device,seed=int(config["seed"]),
        batch=int(training["effective_batch_size"]),epochs=int(training["epochs"]),
        learning_rate=float(training["learning_rate"]),weight_decay=float(training["weight_decay"]),
        model_size=arch["model_size"],history_length=int(config["history_length"]),
        model_id=model_id,train_sha256=_sha256(train_path) if train_path.is_file() else "",
        valid_sha256=_sha256(valid_path) if valid_path.is_file() else "",
        code_version=code_version,resume=bool(resume),refit_steps=refit_steps,
        valid=str(valid_path),
        batch_policy="oom_backoff" if policy.get("name")=="oom_backoff" else "fixed",
        max_probe_batch=int(policy.get("max_probe_batch",262144)),
        min_micro_batch=int(policy.get("min_micro_batch",64)))
    return config_path,config,args


def run(config_path,device="cpu",resume=False,refit_steps=None,code_version=None):
    config_path,config,args=build_args(config_path,device,resume,refit_steps,code_version)
    return fit_main(args)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--refit-steps",type=int)
    parser.add_argument("--code-version")
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    if args.dry_run:
        path,config,namespace=build_args(args.config,args.device,args.resume,args.refit_steps,args.code_version)
        print(json.dumps({"config_path":str(path.relative_to(ROOT)),"model_id":config["model_id"],
            "batch":namespace.batch,"batch_policy":namespace.batch_policy,"output_dir":str(namespace.out)},indent=2))
        return
    return run(args.config,args.device,args.resume,args.refit_steps,args.code_version)


if __name__=="__main__":main()
