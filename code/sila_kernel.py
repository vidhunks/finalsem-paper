"""Kaggle-side runner for SILA-Net experiments (GPU).

Pushed by push_sila.py. Clones the public repo for the SILA code (single source of
truth), reads trace data from attached Kaggle datasets, runs the experiment named by
EXP, and writes incremental JSON to /kaggle/working so an interrupted run still returns
partial results. Token/creds are never referenced here.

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
    """Auto-discover a mounted dataset dir containing prof_traces.npy whose path mentions key.
    Robust to however Kaggle names/nests the mount (the hardcoded slug path was wrong)."""
    for root, _dirs, files in os.walk("/kaggle/input"):
        if "prof_traces.npy" in files and key in root.lower():
            return root
    # fallback: any dir with prof_traces.npy
    for root, _dirs, files in os.walk("/kaggle/input"):
        if "prof_traces.npy" in files:
            print("WARN: key %r not matched; using %s" % (key, root), flush=True); return root
    raise FileNotFoundError("no dataset dir with prof_traces.npy for key=%r" % key)

def main():
    t0 = time.time()
    if not os.path.isdir(CLONE):
        sh("git", "clone", "--depth", "1", REPO, CLONE)
    sys.path.insert(0, os.path.join(CLONE, "code"))
    import torch
    import sila_train as S
    import sila_baselines as B
    ndev = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print("EXP=%s torch=%s cuda=%s n_gpu=%d" % (EXP, torch.__version__, torch.cuda.is_available(), ndev), flush=True)
    if ndev:
        for i in range(ndev):
            print("  gpu%d: %s" % (i, torch.cuda.get_device_name(i)), flush=True)
    print("input tree:", os.listdir("/kaggle/input"), flush=True)
    REF = find_root("ref"); PQM = find_root("pqm4")
    print("REF=%s PQM=%s" % (REF, PQM), flush=True)

    def dump(obj):
        with open(os.path.join(OUT, "%s_result.json" % EXP), "w") as f:
            json.dump(obj, f, indent=2)

    out = {"exp": EXP, "cuda": torch.cuda.is_available()}
    if EXP == "smoke":
        out["rows"] = S.run_indomain(REF, "reference", seeds=(0,), epochs=10)
    elif EXP == "fewshot_ref":
        rows = S.run_fewshot(REF, "reference", seeds=(0, 1, 2), epochs=25, ssl_pretrain_ep=15,
                             on_update=lambda r: dump({"exp": EXP, "rows": r, "partial": True}))
        out["rows"] = rows
    elif EXP == "fewshot_pqm4":
        rows = S.run_fewshot(PQM, "pqm4", seeds=(0, 1, 2), epochs=25, ssl_pretrain_ep=15,
                             on_update=lambda r: dump({"exp": EXP, "rows": r, "partial": True}))
        out["rows"] = rows
    elif EXP == "fewshot_ref_v2":
        # v2: attention pooling (position-aware) + CE-dominant recipe (SSL pretrain-only)
        rows = S.run_fewshot(REF, "reference", seeds=(0, 1, 2), epochs=25, ssl_pretrain_ep=15,
                             pool="attn", w=dict(sem=0.1, ssl=0.0, dis=0.05, unc=0.0),
                             on_update=lambda r: dump({"exp": EXP, "rows": r, "partial": True}))
        out["rows"] = rows
    elif EXP == "fewshot_pqm4_v2":
        rows = S.run_fewshot(PQM, "pqm4", seeds=(0, 1, 2), epochs=25, ssl_pretrain_ep=15,
                             pool="attn", w=dict(sem=0.1, ssl=0.0, dis=0.05, unc=0.0),
                             on_update=lambda r: dump({"exp": EXP, "rows": r, "partial": True}))
        out["rows"] = rows
    elif EXP == "baselines_ref":
        out["rows"] = B.run_baselines(REF, "reference", seeds=(0, 1, 2), epochs=25,
                                      on_update=lambda r: dump({"exp": EXP, "rows": r, "partial": True}))
    elif EXP == "baselines_pqm4":
        out["rows"] = B.run_baselines(PQM, "pqm4", seeds=(0, 1, 2), epochs=25,
                                      on_update=lambda r: dump({"exp": EXP, "rows": r, "partial": True}))
    elif EXP == "transfer":
        rows = S.run_transfer(REF, PQM, seeds=(0, 1, 2), pre_epochs=25, ft_epochs=25, ssl_pretrain_ep=15,
                              on_update=lambda r: dump({"exp": EXP, "rows": r, "partial": True}))
        out["rows"] = rows
    elif EXP == "a11_multiseed_ref":
        out["rows"] = S.run_indomain(REF, "reference", seeds=(0, 1, 2, 3, 4), epochs=25)
    elif EXP == "a11_multiseed_pqm4":
        out["rows"] = S.run_indomain(PQM, "pqm4", seeds=(0, 1, 2, 3, 4), epochs=25)
    else:
        raise SystemExit("unknown EXP %s" % EXP)
    out["minutes"] = round((time.time() - t0) / 60, 1)
    dump(out)
    print("DONE", EXP, out["minutes"], "min", flush=True)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
