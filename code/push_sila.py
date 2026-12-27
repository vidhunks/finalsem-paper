"""Push + run a SILA-Net experiment on Kaggle GPU, poll, pull outputs.

Usage:  python push_sila.py <EXP>        e.g.  python push_sila.py smoke
Env:    KAGGLE_USERNAME (default vidhunks)
Token:  read by the kaggle lib from ~/.kaggle (C:\\Users\\vidhu\\.kaggle); NEVER printed/copied.

Writes the kernel into a temp push dir with EXP baked in, enables GPU+internet, attaches
the trace datasets, pushes, polls status, then pulls /kaggle/working outputs locally into
results/SILA/<EXP>/.
"""
import os, sys, json, time, shutil, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
USER = os.environ.get("KAGGLE_USERNAME", "vidhunks")
_args = [a for a in sys.argv[1:] if not a.startswith("-")]   # positional args (flags excluded)
EXP = _args[0] if _args else "smoke"
SEEDS = _args[1] if len(_args) > 1 else ""   # optional, e.g. "0,1,2,3,4"
# EXP may be a '+'-joined pair; make a Kaggle-valid slug (lowercase, digits, hyphens only)
_slugbase = EXP.replace("_", "-").replace("+", "-and-")
if SEEDS: _slugbase += "-s%d" % len(SEEDS.split(","))
SLUG = "sila-%s" % _slugbase
DATASETS = ["%s/mlkem-ref-profiled" % USER, "%s/mlkem-em-pqm4" % USER]

def kag(*args, capture=False, check=True):
    cmd = [sys.executable, "-m", "kaggle"] + list(args)
    print("+ kaggle", *args, flush=True)
    r = subprocess.run(cmd, capture_output=capture, text=True)
    if capture: return (r.stdout or "") + (r.stderr or "")
    if check and r.returncode != 0: sys.exit("kaggle failed: %s" % " ".join(args))
    return ""

def poll(kid):
    """Poll a kernel's status robustly. Only break on a genuine KernelWorkerStatus terminal
    state -- never on a transient network traceback (which may contain the word 'error')."""
    import re
    while True:
        raw = kag("kernels", "status", kid, capture=True, check=False)
        m = re.search(r"KernelWorkerStatus\.(\w+)", raw)
        state = (m.group(1).lower() if m else "")
        print(time.strftime("%H:%M:%S"), "status:", state or "(no state - transient)", flush=True)
        if state in ("complete", "error", "cancelacknowledged"):
            return state
        time.sleep(60)

def pull_outputs(exp):
    outdir = os.path.join(REPO_ROOT, "results", "SILA", exp); os.makedirs(outdir, exist_ok=True)
    kag("kernels", "output", "%s/%s" % (USER, SLUG), "-p", outdir, check=False)
    print("outputs ->", outdir, flush=True)
    for f in sorted(os.listdir(outdir)):
        if f.endswith(".json"): print("  ", f)

def main():
    # poll-only mode: reattach to an already-pushed kernel and pull when it genuinely finishes.
    #   python push_sila.py <exp> --poll   (optionally <seeds> before --poll)
    if "--poll" in sys.argv:
        print("poll-only for %s/%s" % (USER, SLUG), flush=True)
        poll("%s/%s" % (USER, SLUG)); pull_outputs(EXP); return
    work = os.path.join(HERE, "push_%s" % EXP); os.makedirs(work, exist_ok=True)
    # bake EXP into the kernel copy
    src = open(os.path.join(HERE, "sila_kernel.py")).read()
    src = src.replace('EXP = "smoke"', 'EXP = "%s"' % EXP, 1)
    if SEEDS:   # bake the seed override so the Kaggle runtime (no local env) honours it
        src = src.replace('_sd = os.environ.get("SILA_SEEDS")',
                          '_sd = os.environ.get("SILA_SEEDS") or "%s"' % SEEDS, 1)
    open(os.path.join(work, "sila_kernel.py"), "w").write(src)
    # Title must slugify to SLUG, else Kaggle resolves it to a different (possibly existing)
    # kernel and SaveKernel 409s. Derive the title straight from the slug base.
    meta = {"id": "%s/%s" % (USER, SLUG), "title": "SILA %s" % _slugbase.replace("-", " "),
            "code_file": "sila_kernel.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": DATASETS, "kernel_sources": []}
    json.dump(meta, open(os.path.join(work, "kernel-metadata.json"), "w"), indent=2)
    kag("kernels", "push", "-p", work)
    print("pushed %s/%s; polling..." % (USER, SLUG), flush=True)
    poll("%s/%s" % (USER, SLUG))
    pull_outputs(EXP)

if __name__ == "__main__":
    main()
