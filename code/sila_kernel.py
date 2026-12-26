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
REF = "/kaggle/input/mlkem-ref-profiled"
PQM = "/kaggle/input/mlkem-em-pqm4"

def sh(*c): print("+", *c, flush=True); subprocess.run(list(c), check=True)

def main():
    t0 = time.time()
    if not os.path.isdir("finalsem-paper"):
        sh("git", "clone", "--depth", "1", REPO)
    sys.path.insert(0, os.path.join("finalsem-paper", "code"))
    import torch
    import sila_train as S
    print("EXP=%s torch=%s cuda=%s" % (EXP, torch.__version__, torch.cuda.is_available()), flush=True)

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
