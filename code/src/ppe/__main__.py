"""python -m ppe <command>   (use scripts/ppe.sh)

  train-one --source NAME --fold F --seed N   one LOSO fold run (= loso.train.run_one with the PatchTST variants)
  train     [--sources ..] [--folds ..] [--seeds ..] [--parallel N]   resumable job runner
  report    report/ + SUMMARY.md

Sources (all syscall-only input, LOSO pipeline of loso_unseen_attack = round4 hyper-parameters):
  pt_mean    control: recording_level PatchTST (patch = mean of event embeddings, output repeated)
  pt_lin     order-preserving linear patch embedding + linear flatten head, patch 8
  pt_lin_p4  same, patch 4
  pt_lin_ov  same, patch 8, stride 4 (overlapping patches)
  mamba      Mamba2 (round4 / hids), same pipeline (reference)
Outputs: runs/<source>/<fold>/seed_<n>/ (loso format). Nothing outside this directory is written.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT.parent
os.environ.setdefault("LOSO_OUT", str(ROOT))
os.environ.setdefault("R4_OUT", str(ROOT / "_r4_out"))

SOURCES = {
    "pt_mean": {"name": "pt_mean", "model": "pt_mean", "channels": ["syscall"], "multi": False},
    "pt_lin": {"name": "pt_lin", "model": "pt_lin", "channels": ["syscall"], "multi": False},
    "pt_lin_p4": {"name": "pt_lin_p4", "model": "pt_lin_p4", "channels": ["syscall"], "multi": False},
    "pt_lin_ov": {"name": "pt_lin_ov", "model": "pt_lin_ov", "channels": ["syscall"], "multi": False},
    "mamba": {"name": "mamba", "model": "mamba", "channels": ["syscall"], "multi": False},
}
FOLDS = ["ALL_SEEN", "CVE-2014-0160", "CVE-2017-7529", "CVE-2019-5418", "ZipSlip"]
CONFIG = ROOT / "config" / "base.yaml"


def register():
    import nm.model
    import loso.paths
    import loso.train
    from . import encoders
    orig = nm.model.make_encoder
    nm.model.make_encoder = lambda name, cfg: encoders.make(name, cfg) if name in encoders.VARIANTS else orig(name, cfg)
    nm.model.ENCODERS = tuple(nm.model.ENCODERS) + tuple(encoders.VARIANTS)
    loso.paths.SOURCE.update(SOURCES)
    loso.train.SOURCE.update(SOURCES)
    ssl = loso.train.ssl_loss

    def ssl_loss(model, x, cfg, with_next):          # bidirectional PatchTST: masked SSL only (next would see the future)
        return ssl(model, x, cfg, with_next and model.name not in encoders.VARIANTS)
    loso.train.ssl_loss = ssl_loss


def env():
    src = [str(ROOT / "src"), str(EXP / "loso_unseen_attack" / "src"), str(EXP / "round4" / "src"), str(EXP / "src")]
    return {**os.environ, "PYTHONPATH": os.pathsep.join(src), "TORCHINDUCTOR_CACHE_DIR": str(ROOT / ".cache" / "torchinductor")}


def done(source, fold, seed):
    return (ROOT / "runs" / source / fold / f"seed_{seed}" / "results.json").exists()


def run_jobs(jobs, parallel, logs):
    logs.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not done(*j)]
    print(f"{len(jobs) - len(todo)} done, {len(todo)} to run, {parallel} in parallel", flush=True)
    running, failed = {}, []
    while todo or running:
        while todo and len(running) < parallel:
            s, f, sd = todo.pop(0)
            tag = f"{s}__{f}__seed{sd}"
            d = ROOT / "runs" / s / f / f"seed_{sd}"
            d.mkdir(parents=True, exist_ok=True)
            try:                                     # atomic claim: several runners may share one job list
                os.close(os.open(d / "CLAIM", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                print(f"[SKIP] {tag} claimed by another runner", flush=True)
                continue
            if done(s, f, sd):
                continue
            cmd = [sys.executable, "-m", "ppe", "train-one", "--source", s, "--fold", f, "--seed", str(sd)]
            log = open(logs / f"{tag}.log", "w")
            running[tag] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env(), cwd=ROOT), log, time.time())
            print(f"[{time.strftime('%F %T')}] [START] {tag}", flush=True)
        time.sleep(10)
        for tag, (proc, log, t0) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            del running[tag]
            if proc.returncode:
                failed.append(tag)
            print(f"[{time.strftime('%F %T')}] [{'OK' if proc.returncode == 0 else f'FAILED rc={proc.returncode}'}] {tag} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["train-one", "train", "report"])
    ap.add_argument("--source")
    ap.add_argument("--fold")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--sources", nargs="+", default=list(SOURCES))
    ap.add_argument("--folds", nargs="+", default=FOLDS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    from hids.config import load_config
    cfg = load_config(str(CONFIG))
    for kv in a.set:
        k, v = kv.split("=", 1)
        d = cfg
        for p in k.split(".")[:-1]:
            d = d[p]
        import yaml
        d[k.split(".")[-1]] = yaml.safe_load(v)
    if a.command == "train-one":
        register()
        from loso.train import run_one
        run_one(cfg, a.source, a.fold, a.seed)
    elif a.command == "train":
        jobs = [(s, f, sd) for sd in a.seeds for s in a.sources for f in a.folds]
        failed = run_jobs(jobs, a.parallel, ROOT / "logs")
        if failed:
            print("FAILED:", failed, flush=True)
            sys.exit(1)
    else:
        from .report import report
        report(cfg)


if __name__ == "__main__":
    main()
