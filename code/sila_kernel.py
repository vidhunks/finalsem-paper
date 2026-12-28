"""Kaggle-side runner for SILA-Net experiments (GPU).

Pushed by push_sila.py. Clones the public repo for the SILA code (single source of
truth), reads trace data from attached Kaggle datasets, runs the experiment(s) named by
EXP, and writes incremental JSON to /kaggle/working so an interrupted run still returns
partial results. Token/creds are never referenced here.

Efficiency: EXP may be a single experiment ("fewshot_ref_v2") or a '+'-joined PAIR
("fewshot_ref_v2+baselines_ref"). On a 2-GPU machine (Kaggle "T4 x2") a pair is run as
two child processes, one pinned to each GPU via CUDA_VISIBLE_DEVICES, so both T4s are
busy at once. On a 1-GPU machine the pair runs sequentially in this one kernel (still a
single submission, no self-queuing). Each experiment keeps its data GPU-resident and uses
cudnn.benchmark (set in sila_train) -- numerically identical to the CPU path.

Datasets to attach (push_sila.py sets these):
  mlkem-ref-profiled -> /kaggle/input/mlkem-ref-profiled   (reference: prof_/atk_ *.npy)
  mlkem-em-pqm4      -> /kaggle/input/mlkem-em-pqm4         (pqm4)
"""
import os, sys, json, time, subprocess

EXP = "smoke"          # <-- overwritten by push_sila.py at push time
REPO = "https://github.com/vidhunks/finalsem-paper"
OUT = "/kaggle/working"
CLONE = "/tmp/silarepo"   # clone OUTSIDE /kaggle/working so output stays clean

def sh(*c): print("+", *c, flush=True); subprocess.run(list(c), check=True)

def find_root(key):
    """Auto-discover a mounted dataset dir containing prof_traces.npy whose path mentions key."""
    for root, _dirs, files in os.walk("/kaggle/input"):
        if "prof_traces.npy" in files and key in root.lower():
            return root
    for root, _dirs, files in os.walk("/kaggle/input"):
        if "prof_traces.npy" in files:
            print("WARN: key %r not matched; using %s" % (key, root), flush=True); return root
    raise FileNotFoundError("no dataset dir with prof_traces.npy for key=%r" % key)

def run_single(exp, S, B, REF, PQM):
    """Run one experiment and write /kaggle/working/<exp>_result.json (incrementally)."""
    import torch
    t0 = time.time()
    def dump(obj):
        with open(os.path.join(OUT, "%s_result.json" % exp), "w") as f:
            json.dump(obj, f, indent=2)
    cev = dict(sem=0.1, ssl=0.0, dis=0.05, unc=0.0)   # v2 CE-dominant recipe
    upd = lambda r: dump({"exp": exp, "rows": r, "partial": True})
    out = {"exp": exp, "cuda": torch.cuda.is_available()}
    _sd = os.environ.get("SILA_SEEDS")   # optional override, e.g. "0,1,2,3,4"
    SEEDS = tuple(int(x) for x in _sd.split(",")) if _sd else None
    if exp == "smoke":
        out["rows"] = S.run_indomain(REF, "reference", seeds=(0,), epochs=10)
    elif exp == "fewshot_ref":
        out["rows"] = S.run_fewshot(REF, "reference", seeds=SEEDS or (0, 1, 2), epochs=25, ssl_pretrain_ep=15, on_update=upd)
    elif exp == "fewshot_pqm4":
        out["rows"] = S.run_fewshot(PQM, "pqm4", seeds=(0, 1, 2), epochs=25, ssl_pretrain_ep=15, on_update=upd)
    elif exp == "fewshot_ref_v2":
        out["rows"] = S.run_fewshot(REF, "reference", seeds=SEEDS or (0, 1, 2), epochs=25, ssl_pretrain_ep=15,
                                    pool="attn", w=cev, on_update=upd)
    elif exp == "fewshot_pqm4_v2":
        out["rows"] = S.run_fewshot(PQM, "pqm4", seeds=(0, 1, 2), epochs=25, ssl_pretrain_ep=15,
                                    pool="attn", w=cev, on_update=upd)
    elif exp == "baselines_ref":
        out["rows"] = B.run_baselines(REF, "reference", seeds=(0, 1, 2), epochs=25, on_update=upd)
    elif exp == "baselines_pqm4":
        out["rows"] = B.run_baselines(PQM, "pqm4", seeds=(0, 1, 2), epochs=25, on_update=upd)
    elif exp == "transfer":
        out["rows"] = S.run_transfer(REF, PQM, seeds=SEEDS or (0, 1, 2), pre_epochs=25, ft_epochs=25,
                                     ssl_pretrain_ep=15, on_update=upd)
    elif exp == "ablation_ref":
        out["rows"] = S.run_ablation(REF, "reference", seeds=SEEDS or (0, 1, 2), epochs=25, on_update=upd)
    elif exp == "llm_cond":
        import sila_llm as Lm
        res = Lm.run_llm_cond(REF, PQM, modes=("none", "onehot", "rule", "text"),
                              fracs=(0.05, 0.1, 0.25, 1.0), seeds=SEEDS or (0, 1, 2),
                              epochs=25, on_update=upd)
        out["rows"] = res["rows"]; out["extraction_validation"] = res["extraction_validation"]
    elif exp == "disentangle":
        import sila_probes as P
        out["rows"] = P.run_disentangle_probe(REF, PQM, seeds=SEEDS or (0, 1, 2), epochs=25, on_update=upd)
    elif exp == "uncertainty_ge":
        import sila_probes as P
        out["rows"] = P.run_uncertainty_ge(REF, seeds=SEEDS or (0, 1, 2), epochs=25, on_update=upd)
    elif exp == "a11_multiseed_ref":
        import sila_archfam as AF
        out["rows"] = AF.run_archfam(REF, "reference", seeds=SEEDS or (0, 1, 2, 3, 4), epochs=25, on_update=upd)
    elif exp == "a11_multiseed_pqm4":
        import sila_archfam as AF
        out["rows"] = AF.run_archfam(PQM, "pqm4", seeds=SEEDS or (0, 1, 2, 3, 4), epochs=25, on_update=upd)
    else:
        raise SystemExit("unknown EXP %s" % exp)
    out["minutes"] = round((time.time() - t0) / 60, 1)
    dump(out)
    print("DONE", exp, out["minutes"], "min", flush=True)

def main():
    if not os.path.isdir(CLONE):
        sh("git", "clone", "--depth", "1", REPO, CLONE)
    sys.path.insert(0, os.path.join(CLONE, "code"))
    import torch
    ndev = torch.cuda.device_count() if torch.cuda.is_available() else 0
    sub = os.environ.get("SILA_SUBEXP")   # set in a per-GPU child process
    print("EXP=%s sub=%s torch=%s cuda=%s n_gpu=%d" % (EXP, sub, torch.__version__,
          torch.cuda.is_available(), ndev), flush=True)
    for i in range(ndev):
        print("  gpu%d: %s" % (i, torch.cuda.get_device_name(i)), flush=True)

    exps = [sub] if sub else EXP.split("+")
    # Parent with a multi-experiment pair on >=2 GPUs: fan out one child per GPU.
    if sub is None and len(exps) > 1 and ndev >= 2:
        procs = []
        for i, se in enumerate(exps):
            env = dict(os.environ, SILA_SUBEXP=se, CUDA_VISIBLE_DEVICES=str(i % ndev))
            print("launch child exp=%s on gpu%d" % (se, i % ndev), flush=True)
            procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__)], env=env))
        rc = [p.wait() for p in procs]
        print("children return codes:", rc, flush=True)
        if any(c != 0 for c in rc): raise SystemExit("a child experiment failed: %s" % rc)
        return

    # Single experiment, or sequential fallback on <2 GPUs.
    import sila_train as S, sila_baselines as B
    REF = find_root("ref"); PQM = find_root("pqm4")
    print("REF=%s PQM=%s" % (REF, PQM), flush=True)
    for se in exps:
        run_single(se, S, B, REF, PQM)

if __name__ == "__main__":
    main()
