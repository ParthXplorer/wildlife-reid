"""Rebuild the v1, v2 and v3 submissions from the competition features.

Usage
-----
    python run_pipeline.py --data reid_student_data_main.zip --sift path/to/sift_archives

`--data` is the competition main ZIP, or a directory holding train.csv, test.csv,
sample_submission.csv, miewid_ids.csv and miewid_features.npy.
`--sift` is the directory with the supplied SIFT archives (train parts and test).

The run trains every model from scratch, writes submission_v1.csv, submission_v2.csv and
submission_v3.csv to <work>/output, and compares each file with the submitted version.
A first run needs about 10 GB of free disk space.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOLDERS = ["core", "v1_match_graph", "v2_rank_fusion", "v3_leopard_landmarks"]
REQUIRED = ["train.csv", "test.csv", "sample_submission.csv", "miewid_ids.csv", "miewid_features.npy"]

# SHA-256 of the files that were scored on the public leaderboard.
SUBMITTED = {
    1: "87109ff606c34d9e4d4c9449b8090a6d888a31fe8159bc4989c7a1627c49328d",  # public MAP@5 0.88331
    2: "1de8a5bd3d68e792752d3690344497ec6f5b8766fa77ee9c02f422d8731a9cd9",  # public MAP@5 0.88401
    3: "74edaa20b157a235d7bb36c58de2ef4514b332b35602b4a4ba74933ec011a34b",  # public MAP@5 0.88734
}


def locate(name):
    for folder in FOLDERS:
        path = ROOT / folder / name
        if path.is_file():
            return path
    raise FileNotFoundError(name)


def run(name, args, blas, omp):
    """Run one module as a script with every source folder importable."""
    env = dict(os.environ,
               PYTHONPATH=os.pathsep.join([str(ROOT / f) for f in FOLDERS] + [os.environ.get("PYTHONPATH", "")]),
               OPENBLAS_NUM_THREADS=str(blas), MKL_NUM_THREADS=str(blas), OMP_NUM_THREADS=str(omp))
    print(f"\n>>> {name}", flush=True)
    subprocess.run([sys.executable, str(locate(name)), *map(str, args)], check=True, env=env)


def prepare_data(data, work):
    if data.is_file():
        extracted = work / "competition_global"
        extracted.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(data) as archive:
            for name in REQUIRED:
                with archive.open(name) as source, (extracted / name).open("wb") as dest:
                    shutil.copyfileobj(source, dest)
        data = extracted
    missing = [n for n in REQUIRED if not (data / n).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {missing} in {data}")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--sift", type=Path, required=True)
    p.add_argument("--work", type=Path, default=Path("wildlife_work"))
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()

    work = a.work.expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    data = prepare_data(a.data.expanduser().resolve(), work)
    sift = a.sift.expanduser().resolve()
    if not sift.is_dir():
        raise FileNotFoundError(f"SIFT directory not found: {sift}")
    cache = Path(tempfile.mkdtemp(prefix="cache_", dir=work))
    output = work / "output"
    settings = ROOT / "settings"
    common = ["--data", data, "--cache", cache, "--stage", "test"]

    # core: global retrieval, RootSIFT verification, learned identity and novelty models
    run("run_sift.py", ["--data", data, "--sift-dir", sift, "--cache", cache, "--output", cache / "baseline",
                        "--stage", "final", "--config", settings / "sift_selection.json",
                        "--workers", a.workers], 3, 2)
    # v1: residual visual kernel, image-match graph and its learned edge model
    run("visual_kernel.py", ["--data", data, "--store", cache / "store", "--output", cache / "visual"], 2, 2)
    run("match_graph_features.py", [*common, "--old", cache, "--features-only"], 3, 2)
    run("sift_pairs.py", ["--store", cache / "store", "--cache", cache / "pairs",
                          "--pairs", cache / "test/graph/geometry_pairs.npy", "--workers", a.workers], 1, 1)
    run("match_graph_model.py", [*common, "--old", cache], 2, 3)
    # v2: kernel consensus model used as an extra vote
    run("kernel_witness.py", common, 2, 2)
    # v2/v3 reranking uses a separate graph fit with a single-threaded projection
    late = ["--data", data, "--cache", cache / "rerank", "--old", cache, "--stage", "test"]
    run("match_graph_features.py", [*late, "--features-only"], 1, 1)
    run("sift_pairs.py", ["--store", cache / "store", "--cache", cache / "pairs",
                          "--pairs", cache / "rerank/test/graph/geometry_pairs.npy", "--workers", a.workers], 1, 1)
    run("match_graph_model.py", late, 2, 2)
    # v1, v2 and v3 rankings, landmark votes for leopards, validated CSV export
    run("final_export.py", [data, cache, output], 1, 1)

    print()
    for version, digest in SUBMITTED.items():
        path = output / f"submission_v{version}.csv"
        same = hashlib.sha256(path.read_bytes()).hexdigest() == digest
        print(f"v{version}: {path}  identical to submitted file: {same}")


if __name__ == "__main__":
    main()
