"""Build a Kaggle script kernel that runs cares.py with fixed arguments.

  python make_kernel.py --user sahilatwal255032001 --slug cares-beauty-s0 -- all --dataset beauty --seeds 0
  then:  kaggle kernels push -p kaggle_kernel

The data comes from the private dataset <user>/cares-recsys-data (ratings_Beauty.csv, ml-1m/ratings.dat);
cares.py already searches /kaggle/input. Outputs land in /kaggle/working/cares_out.
"""
import argparse, json, os, shutil

ap = argparse.ArgumentParser()
ap.add_argument("--user", required=True)
ap.add_argument("--slug", required=True)
ap.add_argument("--cpu", action="store_true", help="CPU kernel (no GPU quota)")
ap.add_argument("--attach", action="append", default=[], help="extra dataset to attach (e.g. previous outputs)")
ap.add_argument("--kernel-source", action="append", default=[], help="attach another kernel's output (resume)")
ap.add_argument("args", nargs=argparse.REMAINDER)
a = ap.parse_args()
args = [x for x in a.args if x != "--"]
if "--out" not in args:
    args += ["--out", "/kaggle/working/cares_out"]

out = "kaggle_kernel"
shutil.rmtree(out, ignore_errors=True)
os.makedirs(out)
src = open("cares.py", encoding="utf-8").read()
head = (f"import sys, glob, shutil, os\nsys.argv = ['cares.py'] + {args!r}\n"
        "# resume: copy any attached previous cares_out (pareto.json, finished seeds, prepared data) into working\n"
        "for _p in glob.glob('/kaggle/input/**/cares_out', recursive=True):\n"
        "    shutil.copytree(_p, '/kaggle/working/cares_out', dirs_exist_ok=True); print('resumed from', _p)\n")
open(os.path.join(out, "cares_run.py"), "w", encoding="utf-8").write(head + src)
meta = {"id": f"{a.user}/{a.slug}", "title": a.slug, "code_file": "cares_run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": not a.cpu, "enable_internet": True,
        "dataset_sources": [f"{a.user}/cares-recsys-data"] + a.attach, "competition_sources": [], "kernel_sources": a.kernel_source}
json.dump(meta, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=2)
print(f"kernel {meta['id']} gpu={meta['enable_gpu']} args={args}")
