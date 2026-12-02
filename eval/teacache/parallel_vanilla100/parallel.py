"""Continue the existing Vanilla100 run with one worker per NPU."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import importlib.metadata
import json
from pathlib import Path
import socket
import sys
import tempfile
import traceback


EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(EXPERIMENTS))

import run_f1_i2v as runner
from f1_i2v_inputs import binary_version


GROUP = "vanilla100"
RUN_ID = "f1-i2v-20261111-154445"
EXTRA_BACKEND_FILES = {
    "diffusers_helper/models/hunyuan_video_packed_hgc_terc_morder_1.py",
    "diffusers_helper/models/.ipynb_checkpoints/hunyuan_video_packed_hgc_terc_morder_1-checkpoint.py",
}


def open_run():
    run = (runner.OUTPUTS / RUN_ID).resolve(strict=True)
    provenance = runner.read_json(run / "provenance.json")
    rows = runner.read_json(run / "samples.json")
    if runner.fingerprint(rows) != provenance["samples_sha256"]:
        raise ValueError("Original sample manifest fingerprint does not match")
    group = provenance["groups"][GROUP]
    if (provenance["image_group"] != "origin" or provenance["smoke_limit"] is not None
            or group != runner.GROUPS[GROUP] or provenance["params"] != runner.PARAMS):
        raise ValueError("Vanilla100 settings differ from the original formal run")
    return runner.Journal(run, GROUP, group, runner.fingerprint(provenance)), provenance, rows


def check_sources(provenance, verify_weights):
    code = provenance["code"]
    backend = runner.BACKENDS["huawei"]
    if str(backend) != code["huawei"]["root"]:
        raise ValueError("Vanilla100 backend path differs from the original run")
    backend_files = {str(path.relative_to(backend)) for path in
                     (backend / "diffusers_helper").rglob("*.py")}
    backend_files.add("demo_gradio_f1.py")
    # These standalone ARCache experiments were added after Vanilla100 started.
    # Hash every original backend file, including the imports that select the model.
    original_files = set(code["huawei"]["files"])
    extra = backend_files - original_files - EXTRA_BACKEND_FILES
    if extra:
        raise ValueError(f"Unexpected new Vanilla100 backend files: {sorted(extra)}")
    for directory, hashes in ((backend, code["huawei"]["files"]),
                              (EXPERIMENTS, code["runner"]),
                              (Path(provenance["dataset"]), provenance["input_hashes"])):
        for name, digest in hashes.items():
            path = directory / name
            if runner.sha256(path) != digest:
                raise ValueError(f"Source fingerprint differs from the original run: {path}")

    environment = provenance["environment"]
    if sys.version != environment["python"]:
        raise ValueError("Python version differs from the original run")
    # Use the same enumeration as the original provenance. This venv can
    # expose multiple distributions of the same name from its search path.
    packages = {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()}
    runtime_packages = {"torch", "torch_npu", "diffusers", "transformers", "accelerate",
                        "safetensors", "numpy", "pillow", "imageio", "imageio-ffmpeg"}
    for package, pinned in environment["packages"].items():
        if package.lower() in runtime_packages and packages.get(package) != pinned:
            raise ValueError(f"Package differs from the original run: {package}")
    for binary in ("ffmpeg", "ffprobe"):
        if binary_version(binary) != environment[binary]:
            raise ValueError(f"Media binary differs from the original run: {binary}")

    model_paths, weights = runner.snapshots(Path(provenance["hf_cache"]), verify_weights)
    if weights != provenance["weights"]:
        raise ValueError("Model weights differ from the original run")
    return model_paths


@contextmanager
def try_lock(path, operation, mode):
    with path.open(mode) as handle:
        try:
            fcntl.flock(handle, operation | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def validate_complete(journal, record):
    # Existing complete records were verified before publication. Keep the scan
    # cheap and leave a full hash and decode check to the original audit entry point.
    for kind, relative in record["paths"].items():
        path = journal.run / relative
        if (path.is_symlink() or not path.is_file()
                or path.stat().st_size != record["artifacts"][kind]["bytes"]):
            raise ValueError(f"Completed video is missing or has changed size: {path}")


def process_sample(journal, row, models):
    journal.assert_unpublished(row)
    journal.clear_scratch(row)
    try:
        # A killed process may leave a media subprocess with open files. Keep
        # each attempt in a unique directory until both MP4s are ready.
        with tempfile.TemporaryDirectory(prefix=".attempt-", dir=journal.staging) as name:
            scratch = Path(name)
            timing = runner.worker(models, row, scratch, scratch / "raw.mp4")
            runner.retime(scratch / "raw.mp4", scratch / "eval.mp4")
            scratch.rename(journal.stage(row))
        record = journal.prepare(row, timing)
    except Exception as error:
        previous = journal.get(row)
        if not previous or previous["status"] != "pending":
            status = "oom" if runner.is_oom(error) else (
                "stopped" if isinstance(error, runner.StopGeneration) else "failed")
            journal.record_failure(row, status, traceback.format_exc())
        raise
    journal.publish(row, record)
    print(f"COMPLETE {GROUP}/{row['generation_id']} {timing['seconds']:.2f}s", flush=True)


def run_worker(journal, provenance, rows, device, verify_weights):
    # The legacy runner takes this same lock exclusively. Parallel workers
    # share it and take exclusive per-sample locks before touching any outputs.
    with try_lock(journal.root / ".group.lock", fcntl.LOCK_SH, "r") as joined:
        if not joined:
            raise RuntimeError("Legacy Vanilla100 runner still holds the group lock")
        journal.setup()
        locks = journal.root / ".parallel-locks"
        locks.mkdir(exist_ok=True)
        print(f"Worker {socket.gethostname()} on {device}: checking provenance", flush=True)
        model_paths = check_sources(provenance, verify_weights)
        models = None
        busy = 0
        for row in rows:
            record = journal.get(row)
            if record and record["status"] == "complete":
                validate_complete(journal, record)
                continue
            lock_path = locks / (row["generation_id"] + ".lock")
            with try_lock(lock_path, fcntl.LOCK_EX, "a") as claimed:
                if not claimed:
                    busy += 1
                    continue
                record = journal.get(row)
                if record and record["status"] == "complete":
                    validate_complete(journal, record)
                    continue
                if record and record["status"] == "pending":
                    journal.publish(row, record)
                    print(f"RECOVERED {GROUP}/{row['generation_id']}", flush=True)
                    continue
                if models is None:
                    hardware = runner.device_info(device)
                    for key in ("name", "total_bytes", "torch", "cann"):
                        if hardware[key] != provenance["hardware"][key]:
                            raise ValueError(f"NPU {key} differs from the original run")
                    print(f"Loading and warming up Vanilla100 on {device}", flush=True)
                    with tempfile.TemporaryDirectory(prefix=".warmup-", dir=journal.staging) as name:
                        warmup = Path(name)
                        models = runner.load_models(journal.params, model_paths, device, warmup)
                        runner.worker(models, rows[0], warmup, warmup / "discard.mp4")
                process_sample(journal, row, models)
        print(f"No more work to claim in this pass. Busy samples skipped: {busy}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "preflight", "worker"))
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--verify-weight-bytes", action="store_true")
    args = parser.parse_args()
    journal, provenance, rows = open_run()
    if args.action == "worker":
        run_worker(journal, provenance, rows, args.device, args.verify_weight_bytes)
        return
    if args.action == "preflight":
        check_sources(provenance, args.verify_weight_bytes)
    counts = Counter()
    for row in rows:
        record = journal.get(row)
        if record and record["status"] == "complete":
            validate_complete(journal, record)
        counts[record["status"] if record else "missing"] += 1
    print(json.dumps(dict(run_id=RUN_ID, group=GROUP, total=len(rows), **counts), sort_keys=True))


if __name__ == "__main__":
    main()
