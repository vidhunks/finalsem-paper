#!/usr/bin/env python3
"""Cross-platform driver for the resumable ML-KEM kernel.
Pushes to Kaggle GPU, polls, pulls outputs, rolls checkpoint into a dataset so an
interrupted rerun resumes. Env: KAGGLE_USERNAME, MLKEM_DATASET (user/slug),
EXPERIMENT (default E1), KAGGLE_CLI (full path to kaggle.exe). Token read by the
CLI from ~/.kaggle; never hardcode it."""
import os, sys, json, time, shutil, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
USER = os.environ["KAGGLE_USERNAME"]
EXP  = os.environ.get("EXPERIMENT", "E1")
KAG  = os.environ.get("KAGGLE_CLI", "kaggle")
MLKEM_DATASET = os.environ["MLKEM_DATASET"]
SLUG = "mlkem-sca-%s" % EXP.lower()
CKPT_DS = "%s/mlkem-ckpt-%s" % (USER, EXP.lower())
def kag(*args, check=True, capture=False):
    cmd = [KAG] + list(args); print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=capture, text=True)
    if capture: return (r.stdout or "") + (r.stderr or "")
    if check and r.returncode != 0: sys.exit("kaggle command failed: %s" % " ".join(cmd))
    return ""
def dataset_exists(slug):
    out = kag("datasets", "status", slug, check=False, capture=True)
    return "ready" in out.lower() or "complete" in out.lower()
def main():
    work = os.path.join(HERE, "push_%s" % EXP); os.makedirs(work, exist_ok=True)
    shutil.copy(os.path.join(HERE, "kernel.py"), os.path.join(work, "kernel.py"))
    sources = ['"%s"' % MLKEM_DATASET]
    if dataset_exists(CKPT_DS):
        sources.append('"%s"' % CKPT_DS); print("resume: attaching", CKPT_DS)
    meta = {"id": "%s/%s" % (USER, SLUG), "title": "ML-KEM SCA %s" % EXP,
            "code_file": "kernel.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": json.loads("[" + ",".join(sources) + "]"), "kernel_sources": []}
    with open(os.path.join(work, "kernel-metadata.json"), "w") as f: json.dump(meta, f, indent=2)
    kag("kernels", "push", "-p", work)
    while True:
        st = kag("kernels", "status", "%s/%s" % (USER, SLUG), check=False, capture=True)
        low = st.lower(); print(time.strftime("%H:%M:%S"), "status:", low.strip()[:120])
        if any(k in low for k in ("complete", "error", "cancelacknowledged")): break
        time.sleep(60)
    outdir = os.path.join(HERE, "output_%s" % EXP); os.makedirs(outdir, exist_ok=True)
    kag("kernels", "output", "%s/%s" % (USER, SLUG), "-p", outdir); print("outputs in", outdir)
    ckpt = os.path.join(outdir, "out", "ckpt", EXP, "last.pt")
    if os.path.exists(ckpt):
        stage = os.path.join(HERE, "ckpt_stage_%s" % EXP)
        if os.path.exists(stage): shutil.rmtree(stage)
        shutil.copytree(os.path.join(outdir, "out"), os.path.join(stage, "out"))
        if dataset_exists(CKPT_DS):
            kag("datasets", "version", "-p", stage, "-m", "ckpt %s %s" % (EXP, time.strftime("%F-%H%M")), "-d")
        else:
            with open(os.path.join(stage, "dataset-metadata.json"), "w") as f:
                json.dump({"id": CKPT_DS, "title": "mlkem ckpt %s" % EXP}, f)
            kag("datasets", "create", "-p", stage, "-d")
        print("checkpoint rolled into", CKPT_DS, "- interrupted rerun will resume.")
    man = os.path.join(outdir, "out", "results", "manifest.json")
    if os.path.exists(man):
        print("RESULTS:", json.dumps(json.load(open(man)).get("done", {}), indent=2))
if __name__ == "__main__":
    main()
