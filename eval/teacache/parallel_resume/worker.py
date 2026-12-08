"""Run one FramePack F1 group on this NPU with a shared sample queue."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import importlib
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
TEACACHE = HERE.parent
ROOT = HERE.parents[2]
LEGACY_RUNS = {
    "vanilla100": "f1-i2v-20261111-154445",
    "vanilla50": "f1-i2v-20261113-150755",
    "teacache_slow": "f1-i2v-20261112-200434",
    "teacache_fast": "f1-i2v-20261113-151108",
    "arcache_slow": "f1-i2v-arcache-slow-order2-scalar-20261114-173713",
    "arcache_fast": "f1-i2v-arcache-fast-order2-scalar-20261114-173819",
    "taylorseer": "f1-i2v-taylorseer-order1-20261116-114820",
}
PREVIOUS_WORKER_SHA256 = "9910d10d872d630f65e5c4b53afa434b8fcefb599ee9ad2c5392a6225e3482e9"
RESTART_AFTER_OOM = 75
UNFINISHED = 2


class WarmupOOM(RuntimeError):
    """Warm-up failed before any sample attempt was recorded."""


def runner_directory(group):
    name = "experiments_arcache_order2_scalar" if group.startswith("arcache_") else "experiments"
    return TEACACHE / name


def import_runner(group="vanilla100"):
    sys.path.insert(0, str(runner_directory(group)))
    return importlib.import_module("run_f1_i2v")


def source_hashes(runner, directory):
    return {p.name: runner.sha256(p) for p in sorted(directory.glob("*f1_i2v*.py"))}


def read_work(runner, run, legacy):
    data = runner.read_json(run / "provenance.json")
    rows = runner.read_json(run / "samples.json")
    if runner.fingerprint(rows) != data["samples_sha256"]:
        raise ValueError(f"Sample manifest fingerprint differs: {run}")
    if not legacy and data.get("parallel_resume") != 1 and data.get("parallel_groups") != 1:
        raise ValueError("Use a run initialized by the parallel runner")
    return data, rows


def initialize(args, runner, run):
    rows, hashes = runner.load_samples(args.dataset, args.image_group)
    if args.sample_limit:
        rows = rows[:args.sample_limit]
    if not rows:
        raise ValueError("No samples in the selected image group")
    _, weights = runner.snapshots(args.hf_cache, args.verify_weight_bytes)
    args.smoke_limit = args.sample_limit
    data = runner.provenance(args, rows, hashes, weights, device=None)
    data["groups"] = {group: runner.GROUPS[group] for group in args.groups}
    data["parallel_resume"] = 1
    data["samples_sha256"] = runner.fingerprint(rows)
    data["code"]["scalar_runner"] = source_hashes(runner, runner_directory("arcache_slow"))
    data["code"]["parallel_entry"] = runner.sha256(Path(__file__))
    data["code"]["taylor_wrapper"] = runner.sha256(TEACACHE / "accelerate_mode/taylorseer.py")
    runner.initialize_run(run, data, rows)
    print(f"{run} ready: {len(rows)} samples per group, {len(data['groups'])} groups", flush=True)


def checked_model_paths(args, runner, data):
    code = data["code"]
    group = args.group
    preset = data["groups"][group]
    directory = runner_directory(group)
    backend = runner.BACKENDS[preset["backend"]]
    recorded = code[preset["backend"]]
    if str(backend) != recorded["root"] or runner.PARAMS != data["params"]:
        raise ValueError("Backend path or generation parameters differ from the selected run")
    backend_files = {p.relative_to(backend).as_posix()
                     for p in (backend / "diffusers_helper").rglob("*.py")}
    backend_files.add("demo_gradio_f1.py")
    allowed = set(recorded["files"])
    if args.legacy and preset["backend"] == "huawei" and preset["mode"] == "None":
        allowed.update({
            "diffusers_helper/models/hunyuan_video_packed_hgc_terc_morder_1.py",
            "diffusers_helper/models/.ipynb_checkpoints/hunyuan_video_packed_hgc_terc_morder_1-checkpoint.py",
        })
    if backend_files - allowed:
        raise ValueError(f"Unexpected backend files: {sorted(backend_files - allowed)}")
    runner_key = "scalar_runner" if group.startswith("arcache_") and not args.legacy else "runner"
    for root, hashes in ((backend, recorded["files"]), (directory, code[runner_key]),
                         (Path(data["dataset"]), data["input_hashes"])):
        for relative, checksum in hashes.items():
            path = root / relative
            if runner.sha256(path) != checksum:
                raise ValueError(f"Source fingerprint differs from the selected run: {path}")
    if not args.legacy:
        expected_entry = (PREVIOUS_WORKER_SHA256 if data.get("parallel_groups") == 1
                          else runner.sha256(Path(__file__)))
        if code["parallel_entry"] != expected_entry:
            raise ValueError("Parallel worker source differs from the initialized run")
    if group == "taylorseer":
        wrapper = TEACACHE / "accelerate_mode/taylorseer.py"
        if args.legacy:
            expected = "ccce8370d1a1de10728c1afe971294d170909be21107441027c1646bbc3bf5cd"
        else:
            expected = code["taylor_wrapper"]
        if runner.sha256(wrapper) != expected:
            raise ValueError(f"TaylorSeer wrapper fingerprint differs: {wrapper}")
    from importlib.metadata import distributions
    from f1_i2v_inputs import binary_version

    env = data["environment"]
    actual = {item.metadata["Name"]: item.version for item in distributions()}
    runtime_names = {"torch", "torch-npu", "torchvision", "diffusers", "transformers",
                     "accelerate", "safetensors", "numpy", "pillow", "imageio", "av"}
    if (sys.version != env["python"] or any(
            actual.get(name) != version for name, version in env["packages"].items()
            if name.lower().replace("_", "-") in runtime_names)):
        raise ValueError("Python or inference package versions differ from the selected run")
    if any(binary_version(name) != env[name] for name in ("ffmpeg", "ffprobe")):
        raise ValueError("FFmpeg or FFprobe version differs from the selected run")
    paths, weights = runner.snapshots(Path(data["hf_cache"]), args.verify_weight_bytes)
    if weights != data["weights"]:
        raise ValueError("Model weights differ from the selected run")
    return paths


def timed_worker(runner, models, row, stage):
    from PIL import Image
    from diffusers_helper.k_diffusion.uni_pc_fm import FlowMatchUniPC

    stages = dict.fromkeys(("denoise_seconds", "text_encode_seconds", "image_vae_encode_seconds",
                            "vision_encode_seconds", "vae_decode_seconds", "input_png_write_seconds",
                            "raw_mp4_encode_write_seconds"), 0.0)
    denoise_calls = 0

    def timer(fn, key, *, accelerator=False):
        def measured(*args, **kwargs):
            nonlocal denoise_calls
            if accelerator:
                models.api.synchronize(models.device)
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            if accelerator:
                models.api.synchronize(models.device)
            stages[key] += time.perf_counter() - start
            if key == "denoise_seconds":
                denoise_calls += 1
            return result
        return measured

    timed_hooks = {
        name: timer(models.ns[name], key, accelerator=True)
        for name, key in (("encode_prompt_conds", "text_encode_seconds"),
                          ("vae_encode", "image_vae_encode_seconds"),
                          ("hf_clip_vision_encode", "vision_encode_seconds"),
                          ("vae_decode", "vae_decode_seconds"))
    }
    # The existing runner still controls seeding, MP4 validation and its wall-clock boundary.
    with ExitStack() as patches:
        patches.enter_context(patch.dict(models.ns, timed_hooks))
        patches.enter_context(patch.object(FlowMatchUniPC, "sample",
            timer(FlowMatchUniPC.sample, "denoise_seconds", accelerator=True)))
        patches.enter_context(patch.object(Image.Image, "save",
            timer(Image.Image.save, "input_png_write_seconds")))
        patches.enter_context(patch.object(models, "save",
            timer(models.save, "raw_mp4_encode_write_seconds")))
        result = runner.worker(models, row, stage, stage / "raw.mp4")
    if denoise_calls != runner.PARAMS["sections"]:
        raise ValueError(f"Expected {runner.PARAMS['sections']} UniPC sections; got {denoise_calls}")
    stages["input_encode_seconds"] = sum(stages[key] for key in (
        "text_encode_seconds", "image_vae_encode_seconds", "vision_encode_seconds"))
    return {**result, **stages}


@contextmanager
def file_lock(path, mode):
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "rb") as handle:
        try:
            fcntl.flock(handle, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def load_models(runner, preset, paths, device, journal, row, warmup):
    load = runner.load_models
    if preset["backend"] == "taylor":
        sys.path.insert(0, str(TEACACHE / "accelerate_mode"))
        load = importlib.import_module("taylorseer").with_taylorseer_settings(load)
    with tempfile.TemporaryDirectory(prefix=".warmup-", dir=journal.staging) as name:
        stage = Path(name)
        models = load(preset, paths, device, stage)
        if warmup:
            try:
                runner.worker(models, row, stage, stage / "discard.mp4")
            except Exception as error:
                if runner.is_oom(error):
                    raise WarmupOOM("OOM during warm-up, restarting without warm-up") from error
                raise
    return models


def oom_attempts(record):
    return max(1, sum(attempt["status"] == "oom" for attempt in record.get("attempts", [])))


def validate_complete(journal, record):
    for kind, relative in record["paths"].items():
        path = journal.run / relative
        if (path.is_symlink() or not path.is_file()
                or path.stat().st_size != record["artifacts"][kind]["bytes"]):
            raise ValueError(f"Missing or changed finished video: {path}")


def process_sample(runner, journal, row, models):
    journal.assert_unpublished(row)
    journal.clear_scratch(row)
    stage = journal.stage(row)
    stage.mkdir()
    try:
        timing = timed_worker(runner, models, row, stage)
        start = time.perf_counter()
        runner.retime(stage / "raw.mp4", stage / "eval.mp4")
        timing["retime_encode_write_seconds"] = time.perf_counter() - start
        start = time.perf_counter()
        record = journal.prepare(row, timing)
    except Exception as error:
        old = journal.get(row)
        if old and old["status"] == "pending":
            raise
        status = "oom" if runner.is_oom(error) else "failed"
        journal.record_failure(row, status, traceback.format_exc())
        if status == "oom":
            traceback.print_exc()
            return RESTART_AFTER_OOM
        raise
    record = journal.publish(row, record)
    timing["artifact_prepare_publish_seconds"] = time.perf_counter() - start
    runner.atomic_json(journal.record_path(row), record)
    print(f"COMPLETE {journal.group}/{row['generation_id']} worker={timing['seconds']:.3f}s "
          f"denoise={timing['denoise_seconds']:.3f}s", flush=True)
    return 0


def worker(args, runner, run, data, rows, policy):
    paths = checked_model_paths(args, runner, data)
    preset = data["groups"][args.group]
    if args.legacy:
        hardware = runner.device_info(args.device)
        if any(hardware[key] != data["hardware"][key]
               for key in ("name", "total_bytes", "torch", "cann")):
            raise ValueError("NPU hardware or runtime differs from the selected historical run")
    journal = runner.Journal(run, args.group, preset, runner.fingerprint(data))
    journal.setup()
    models = None
    with file_lock(journal.root / ".group.lock", fcntl.LOCK_SH) as joined:
        if not joined:
            raise RuntimeError(f"A serial worker holds {journal.root / '.group.lock'}")
        locks = journal.root / ".parallel-locks"
        locks.mkdir(exist_ok=True)
        if locks.is_symlink():
            raise ValueError(f"Unexpected sample lock directory: {locks}")
        remaining, round_number = rows, 0
        if policy == "retry" and any(journal.records.iterdir()):
            remaining = sorted(rows, key=lambda row: (journal.get(row) or {}).get("status") != "oom")
        unfinished = []
        while remaining:
            deferred = []
            while remaining:
                busy = []
                for row in remaining:
                    sample = row["generation_id"]
                    with file_lock(locks / f"{sample}.lock", fcntl.LOCK_EX) as claimed:
                        if not claimed:
                            busy.append(row)
                            continue
                        record = journal.get(row)
                        status = record["status"] if record else None
                        if status == "complete":
                            validate_complete(journal, record)
                            continue
                        if status == "pending":
                            journal.publish(row, record)
                            print(f"RECOVERED {args.group}/{sample}", flush=True)
                            continue
                        if status == "oom":
                            attempts = oom_attempts(record)
                            if attempts > args.oom_retries:
                                unfinished.append(sample)
                                continue
                            if policy == "defer" and attempts > round_number:
                                deferred.append(row)
                                continue
                        elif status and not args.retry_failed:
                            unfinished.append(sample)
                            continue
                        if models is None:
                            try:
                                models = load_models(
                                    runner, preset, paths, args.device, journal, rows[0],
                                    warmup=not data["smoke_limit"] and args._attempt == "warm",
                                )
                            except WarmupOOM as error:
                                print(error, file=sys.stderr, flush=True)
                                return RESTART_AFTER_OOM
                        print(f"CLAIM {args.group}/{sample}", flush=True)
                        result = process_sample(runner, journal, row, models)
                        if result:
                            return result
                remaining = busy
                if remaining:
                    time.sleep(5)
            remaining = deferred
            round_number += 1
            if remaining:
                print(f"{args.group}: {len(remaining)} OOM samples in retry round {round_number}",
                      flush=True)
        if unfinished:
            print(f"{args.group}: {len(unfinished)} unfinished (first 10: {unfinished[:10]})",
                  file=sys.stderr, flush=True)
            return UNFINISHED
        print(f"COMPLETE RUN {run.name}/{args.group}", flush=True)
        return 0


def supervise(args, policy):
    device_lock = Path(tempfile.gettempdir()) / f"framepack-{socket.gethostname()}-{args.device}.lock"
    with file_lock(device_lock, fcntl.LOCK_EX) as acquired:
        if not acquired:
            raise RuntimeError(f"Another group worker is already using {args.device} on this host")
        command = [sys.executable, "-Bu", str(Path(sys.argv[0]).resolve()), *sys.argv[1:]]
        attempt = "warm"
        while True:
            result = subprocess.run([*command, "--_attempt", attempt], check=False)
            if result.returncode != RESTART_AFTER_OOM:
                return result.returncode if result.returncode >= 0 else 128 - result.returncode
            print(f"{args.group}: OOM, restarting in {args.oom_delay:g}s ({policy})", flush=True)
            time.sleep(args.oom_delay)
            attempt = "cold"


def main(policy):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="worker",
                        choices=("init", "preflight", "worker", "status", "audit"))
    parser.add_argument("--run-id")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--group", choices=LEGACY_RUNS)
    parser.add_argument("--groups", nargs="+", choices=LEGACY_RUNS, default=list(LEGACY_RUNS))
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--dataset", type=Path, default=ROOT.parent / "vbench_i2v_inputs")
    parser.add_argument("--hf-cache", type=Path, default=ROOT / "hf_download/hub")
    parser.add_argument("--image-group", default="origin",
                        choices=("origin", "crop/1-1", "crop/8-5", "crop/7-4", "crop/16-9"))
    parser.add_argument("--sample-limit", type=int)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--verify-weight-bytes", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--oom-retries", type=int, default=2,
                        help="Additional tries per sample after its first OOM (default: 2)")
    parser.add_argument("--oom-delay", type=int, default=30,
                        help="Seconds before restarting the worker after an OOM (default: 30)")
    parser.add_argument("--_attempt", choices=("warm", "cold"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.legacy:
        if not args.group or args.run_id or args.action == "init":
            parser.error("--legacy requires --group and selects its original run automatically")
        args.run_id = LEGACY_RUNS[args.group]
    elif args.group and not args.run_id and args.action != "init":
        args.legacy = True
        args.run_id = LEGACY_RUNS[args.group]
    if not args.run_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", args.run_id):
        parser.error("--run-id is required and must be a single safe directory name")
    if args.action in ("preflight", "worker") and not args.group:
        parser.error("--group is required for preflight and worker")
    if not re.fullmatch(r"npu:[0-9]+", args.device):
        parser.error("--device must be an explicit NPU index, e.g. npu:0")
    if args.sample_limit is not None and (args.action != "init" or args.sample_limit < 1):
        parser.error("--sample-limit is a positive integer for init only")
    if args.action == "init" and len(set(args.groups)) != len(args.groups):
        parser.error("--groups cannot contain duplicates")
    if args.oom_retries < 0 or args.oom_delay < 0:
        parser.error("--oom-retries and --oom-delay must be nonnegative")
    runner = import_runner(args.group or "vanilla100")
    run = args.outputs.resolve(strict=True) / args.run_id
    if args.action == "init":
        args.dataset = args.dataset.resolve(strict=True)
        args.hf_cache = args.hf_cache.resolve(strict=True)
        initialize(args, runner, run)
        return 0
    data, rows = read_work(runner, run, args.legacy)
    if args.group and args.group not in data["groups"]:
        parser.error(f"{args.group} is not in this run")
    if args.action in ("status", "audit"):
        complete = runner.report(run, args.group, data["groups"], rows, runner.fingerprint(data),
                                 audit=args.action == "audit")
        return 0 if complete or args.action == "status" else 1
    if args.action == "preflight":
        checked_model_paths(args, runner, data)
        print(f"Ready: {run}/{args.group}")
        return 0
    if args._attempt:
        return worker(args, runner, run, data, rows, policy)
    try:
        return supervise(args, policy)
    except KeyboardInterrupt:
        return 130
