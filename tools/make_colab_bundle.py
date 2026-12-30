"""Bundle the Colab CPU training kit into colab/hide_seek_colab_bundle.zip.

Contents (all under the ``pedestrian-hide-and-seek/`` prefix so the zip can be
unpacked straight into ``/content`` on Colab):

  lib/arena_common/*.py            shared rules engine, spec, scripted baselines, NumPy runtime
  training/*.py                    BC warm start, MAPPO trainer, fast env, models, evaluation
  tests/test_core.py, test_models.py
  configs/eval_matrix.json
  data/policies/bc_{hider,seeker}.npz  behaviour-cloning warm-start actors (skip BC on Colab)
  colab/hide_seek_colab.ipynb      the notebook itself
  COLAB_README.md                  short orientation note

The zip is written with fixed timestamps so identical sources give identical
bytes.  A manifest (file list, sizes, sha256) is saved to colab/bundle_manifest.json.
No training data, checkpoints or Webots worlds are included.

Usage:  python tools/make_colab_bundle.py [--no-bc] [--out colab/hide_seek_colab_bundle.zip]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "pedestrian-hide-and-seek"
FIXED_DT = (2026, 1, 1, 0, 0, 0)

COLAB_README = """# Pedestrian hide-and-seek — Colab CPU bundle

1. Upload this zip to `/content` in a Colab notebook (runtime type: **CPU**).
2. Open `pedestrian-hide-and-seek/colab/hide_seek_colab.ipynb` (or the copy you downloaded separately).
3. Run the cells top to bottom: unpack -> tests -> BC warm start (skipped, actors are included) ->
   stage 1 hider (vs scripted) -> stage 1 seeker (vs scripted) -> stage 2 self-play (`--no-comm` for the ablation) ->
   resume / evaluation / download.

The final exported actors `data/train/<run>/exports/final_{hider,seeker}.npz` are plain NumPy `gru_v1`
weights (no torch needed to run them). Copy them back into the same paths of the local project and run
`training/eval_matrix.py`, `training/tournament.py`, `training/roles.py` and the Webots front-end.

CPU reference on a 4-core laptop: ~50-65 s per MAPPO iteration at 16 envs (5 120 env steps + 4 PPO epochs).
"""


def _collect(include_bc: bool) -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = []

    def add_dir(rel: str, pattern: str = "*.py") -> None:
        for p in sorted((ROOT / rel).glob(pattern)):
            if p.is_file() and "__pycache__" not in p.parts:
                items.append((f"{rel}/{p.name}", p))

    add_dir("lib/arena_common", "*.py")
    for name in ("bc_warmstart.py", "evaluate.py", "eval_matrix.py", "fast_env.py", "models.py",
                 "train_mappo.py", "__init__.py"):
        p = ROOT / "training" / name
        if p.exists():
            items.append((f"training/{name}", p))
    for name in ("test_core.py", "test_models.py"):
        p = ROOT / "tests" / name
        if p.exists():
            items.append((f"tests/{name}", p))
    items.append(("configs/eval_matrix.json", ROOT / "configs" / "eval_matrix.json"))
    if include_bc:
        for team in ("hider", "seeker"):
            p = ROOT / "data" / "policies" / f"bc_{team}.npz"
            if p.exists():
                items.append((f"data/policies/bc_{team}.npz", p))
    nb = ROOT / "colab" / "hide_seek_colab.ipynb"
    if not nb.exists():
        raise SystemExit(f"missing {nb}; run tools/make_colab_notebook.py first")
    items.append(("colab/hide_seek_colab.ipynb", nb))
    items.append(("COLAB_README.md", None))  # generated text
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="colab/hide_seek_colab_bundle.zip")
    ap.add_argument("--no-bc", action="store_true", help="do not embed the BC warm-start actors")
    ap.add_argument("--manifest", default="colab/bundle_manifest.json")
    args = ap.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    items = _collect(include_bc=not args.no_bc)
    files = []
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel, path in items:
            arcname = f"{PREFIX}/{rel}"
            info = zipfile.ZipInfo(arcname, date_time=FIXED_DT)
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            if path is None:
                data = COLAB_README.encode("utf-8")
            else:
                data = path.read_bytes()
            zf.writestr(info, data)
            files.append({"path": arcname, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()[:16]})
    blob = out.read_bytes()
    manifest = {
        "schema": "pedestrian_colab_bundle_v1",
        "bundle": out.name,
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "prefix": PREFIX,
        "included_bc": not args.no_bc,
        "n_files": len(files),
        "files": files,
    }
    man = Path(args.manifest)
    if not man.is_absolute():
        man = ROOT / man
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(blob) / 1024:.1f} KB, {len(files)} files, sha256={manifest['sha256'][:16]}...)")
    print(f"wrote {man}")
    for f in files:
        print(f"  {f['bytes']:>9d}  {f['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
