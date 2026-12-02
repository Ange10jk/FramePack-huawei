"""Resume the formal TaylorSeer and ARCache Slow runs on multiple NPUs."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
import traceback
from types import ModuleType


TEACACHE = Path(__file__).resolve().parents[1]
RUNS = {
    "taylorseer": ("f1-i2v-taylorseer-order1-20261116-114820", "experiments"),
    "arcache_slow": ("f1-i2v-arcache-slow-order2-scalar-20261114-173713",
                    "experiments_arcache_order2_scalar"),
}
TAYLOR_WRAPPER_HASH = "ccce8370d1a1de10728c1afe971294d170909be21107441027c1646bbc3bf5cd"
RUNTIME_PACKAGES = {"torch", "torch_npu", "diffusers", "transformers", "accelerate",
                    "safetensors", "numpy", "pillow", "imageio", "imageio-ffmpeg", "av"}


def open_run(group):
    run_id, directory = RUNS[group]
    experiments = TEACACHE / directory
    sys.path.insert(0, str(experiments))
    runner = importlib.import_module("run_f1_i2v")
    run = (runner.OUTPUTS / run_id).resolve(strict=True)
    original = runner.read_json(run / "provenance.json")
    rows = runner.read_json(run / "samples.json")
    if runner.fingerprint(rows) != original["samples_sha256"]:
        raise ValueError("Original sample manifest fingerprint does not match")
    if (original["image_group"] != "origin" or original["smoke_limit"] is not None
            or runner.PARAMS != original["params"]):
        raise ValueError("Original formal run settings differ from the selected runner")

    params = original["groups"][group]
    load_models = runner.load_models
    expected = runner.GROUPS[group]
    if group == "taylorseer":
        wrapper = TEACACHE / "accelerate_mode" / "taylorseer.py"
        source = wrapper.read_bytes()
        if hashlib.sha256(source).hexdigest() != TAYLOR_WRAPPER_HASH:
            raise ValueError(f"TaylorSeer loader has changed: {wrapper}")
        module = ModuleType("parallel_taylorseer_loader")
        module.__file__ = str(wrapper)
        exec(compile(source, str(wrapper), "exec"), vars(module))
        expected = module.CONFIG
        load_models = module.with_taylorseer_settings(load_models)
    if params != expected:
        raise ValueError(f"{group} does not match the original preset")
    journal = runner.Journal(run, group, params, runner.fingerprint(original))
    return runner, experiments, journal, original, rows, load_models


def check_sources(runner, experiments, original, params, verify_weights):
    code = original["code"]
    backend_key = params["backend"]
    backend = runner.BACKENDS[backend_key]
    recorded_backend = code[backend_key]
    backend_files = {p.relative_to(backend).as_posix() for p in
                     (backend / "diffusers_helper").rglob("*.py")}
    backend_files.add("demo_gradio_f1.py")
    if str(backend) != recorded_backend["root"] or backend_files != recorded_backend["files"].keys():
        raise ValueError(f"Backend path or Python file set differs from the original run: {backend}")
    for directory, hashes in ((backend, recorded_backend["files"]),
                              (experiments, code["runner"]),
                              (Path(original["dataset"]), original["input_hashes"])):
        for name, digest in hashes.items():
            path = directory / name
            if runner.sha256(path) != digest:
                raise ValueError(f"Source fingerprint differs from the original run: {path}")

    environment = original["environment"]
    if sys.version != environment["python"]:
        raise ValueError("Python version differs from the original run")
    # Preserve the legacy runner's enumeration, including duplicate installations.
    packages = {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()}
    for package, pinned in environment["packages"].items():
        if package.lower() in RUNTIME_PACKAGES and packages.get(package) != pinned:
            raise ValueError(f"Package differs from the original run: {package}")
    inputs = importlib.import_module("f1_i2v_inputs")
    for binary in ("ffmpeg", "ffprobe"):
        if inputs.binary_version(binary) != environment[binary]:
            raise ValueError(f"Media binary differs from the original run: {binary}")
    paths, weights = runner.snapshots(Path(original["hf_cache"]), verify_weights)
    if weights != original["weights"]:
        raise ValueError("Model weights differ from the original run")
    return paths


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
    for kind, relative in record["paths"].items():
        path = journal.run / relative
        if (path.is_symlink() or not path.is_file()
                or path.stat().st_size != record["artifacts"][kind]["bytes"]):
            raise ValueError(f"Completed video is missing or has changed size: {path}")


def process_sample(runner, journal, row, models):
    journal.assert_unpublished(row)
    journal.clear_scratch(row)
    try:
        # Keep a private directory until any media subprocess has returned.
        with tempfile.TemporaryDirectory(prefix=".attempt-", dir=journal.staging) as name:
            scratch = Path(name)
            timing = runner.worker(models, row, scratch, scratch / "raw.mp4")
            runner.retime(scratch / "raw.mp4", scratch / "eval.mp4")
            scratch.rename(journal.stage(row))
        record = journal.prepare(row, timing)
    except Exception as error:
        previous = journal.get(row)
        if not previous or previous["status"] != "pending":
            status = "failed"
            if runner.is_oom(error):
                status = "oom"
            elif isinstance(error, runner.StopGeneration):
                status = "stopped"
            journal.record_failure(row, status, traceback.format_exc())
        raise
    journal.publish(row, record)
    print(f"COMPLETE {journal.group}/{row['generation_id']} {timing['seconds']:.2f}s", flush=True)


def load_worker_models(runner, load_models, journal, original, paths, device, warmup_row):
    hardware = runner.device_info(device)
    for key in ("name", "total_bytes", "torch", "cann"):
        if hardware[key] != original["hardware"][key]:
            raise ValueError(f"NPU {key} differs from the original run")
    print(f"Loading {journal.group} on {device}, physical NPU {runner.physical_device()} "
          f"(ASCEND_VISIBLE_DEVICES={os.getenv('ASCEND_VISIBLE_DEVICES')})", flush=True)
    with tempfile.TemporaryDirectory(prefix=".warmup-", dir=journal.staging) as name:
        warmup = Path(name)
        models = load_models(journal.params, paths, device, warmup)
        runner.worker(models, warmup_row, warmup, warmup / "discard.mp4")
    return models


def record_counts(journal, rows):
    counts = Counter()
    remaining = []
    for row in rows:
        record = journal.get(row)
        status = record["status"] if record else "missing"
        counts[status] += 1
        if status == "complete":
            validate_complete(journal, record)
        else:
            remaining.append(row)
    return counts, remaining


def run_worker(runner, experiments, journal, original, rows, load_models, args):
    # The serial runner acquires this inode exclusively. Sample locks and
    # publication stay on the shared mount so different containers cooperate.
    with try_lock(journal.root / ".group.lock", fcntl.LOCK_SH, "r") as joined:
        if not joined:
            raise RuntimeError(f"Serial {journal.group} runner still holds the group lock")
        journal.setup()
        locks = journal.root / ".parallel-locks"
        locks.mkdir(exist_ok=True)
        if locks.is_symlink():
            raise ValueError(f"Sample lock directory must not be a symlink: {locks}")
        print(f"{socket.gethostname()} joining {journal.run.name}/{journal.group}", flush=True)
        paths = check_sources(runner, experiments, original, journal.params, args.verify_weight_bytes)
        counts, remaining = record_counts(journal, rows)
        print(f"Initial counts: {dict(counts)}", flush=True)
        models = None
        while remaining:
            busy = []
            for row in remaining:
                lock_path = locks / (row["generation_id"] + ".lock")
                with try_lock(lock_path, fcntl.LOCK_EX, "a") as claimed:
                    if not claimed:
                        busy.append(row)
                        continue
                    record = journal.get(row)
                    if record and record["status"] == "complete":
                        validate_complete(journal, record)
                        continue
                    if record and record["status"] == "pending":
                        journal.publish(row, record)
                        print(f"RECOVERED {journal.group}/{row['generation_id']}", flush=True)
                        continue
                    print(f"CLAIM {journal.group}/{row['generation_id']}", flush=True)
                    if models is None:
                        models = load_worker_models(runner, load_models, journal, original,
                                                    paths, args.device, rows[0])
                    process_sample(runner, journal, row, models)
            remaining = busy
            if remaining:
                print(f"Waiting for {len(remaining)} in-flight sample(s)", flush=True)
                time.sleep(15)
        print(f"COMPLETE RUN {journal.run.name}/{journal.group}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "preflight", "worker"))
    parser.add_argument("--group", choices=RUNS, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--verify-weight-bytes", action="store_true")
    args = parser.parse_args()
    runner, experiments, journal, original, rows, load_models = open_run(args.group)
    if args.action == "worker":
        run_worker(runner, experiments, journal, original, rows, load_models, args)
        return
    if args.action == "preflight":
        check_sources(runner, experiments, original, journal.params, args.verify_weight_bytes)
    counts, _ = record_counts(journal, rows)
    print(json.dumps(dict(run_id=journal.run.name, group=journal.group, total=len(rows), **counts),
                     sort_keys=True))


if __name__ == "__main__":
    main()
