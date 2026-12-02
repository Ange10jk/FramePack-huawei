"""Resume a parallel run, deferring samples after two consecutive OOMs."""

import argparse
import fcntl
import subprocess
import sys
import time
import traceback

import parallel


MAIN_LIMIT = 2
FINAL_LIMIT = MAIN_LIMIT + 1
RESTART_AFTER_OOM = 75
START_FINAL_PASS = 76
UNFINISHED = 2


def oom_streak(record):
    if not record or record["status"] != "oom":
        return 0
    count = 0
    for attempt in reversed(record.get("attempts", [])):
        if attempt["status"] != "oom":
            break
        count += 1
    return max(1, count)


def run_attempt(args):
    runner, experiments, journal, original, rows, load_models = parallel.open_run(args.group)
    final_pass = args.attempt == "final"
    limit = FINAL_LIMIT if final_pass else MAIN_LIMIT
    with parallel.try_lock(journal.root / ".group.lock", fcntl.LOCK_SH, "r") as joined:
        if not joined:
            raise RuntimeError(f"Serial {journal.group} runner still holds the group lock")
        journal.setup()
        locks = journal.root / ".parallel-locks"
        locks.mkdir(exist_ok=True)
        if locks.is_symlink():
            raise ValueError(f"Sample lock directory must not be a symlink: {locks}")
        paths = parallel.check_sources(
            runner, experiments, original, journal.params, args.verify_weight_bytes
        )
        counts, remaining = parallel.record_counts(journal, rows)
        print(f"{journal.group} {args.attempt} pass: {dict(counts)}", flush=True)
        models = None
        deferred = []
        while remaining:
            busy = []
            for row in remaining:
                sample = row["generation_id"]
                with parallel.try_lock(locks / f"{sample}.lock", fcntl.LOCK_EX, "a") as claimed:
                    if not claimed:
                        busy.append(row)
                        continue
                    record = journal.get(row)
                    if record and record["status"] == "complete":
                        parallel.validate_complete(journal, record)
                        continue
                    if record and record["status"] == "pending":
                        journal.publish(row, record)
                        print(f"RECOVERED {journal.group}/{sample}", flush=True)
                        continue
                    streak = oom_streak(record)
                    if streak >= limit or (final_pass and streak < MAIN_LIMIT):
                        deferred.append(sample)
                        print(f"DEFER {journal.group}/{sample} (consecutive OOMs: {streak})",
                              flush=True)
                        continue
                    if models is None:
                        models = parallel.load_worker_models(
                            runner, load_models, journal, original, paths, args.device, rows[0]
                        )
                    print(f"CLAIM {journal.group}/{sample}", flush=True)
                    try:
                        parallel.process_sample(runner, journal, row, models)
                    except Exception as error:
                        # Restart only when this sample acquired a new OOM record.
                        if not runner.is_oom(error) or oom_streak(journal.get(row)) <= streak:
                            raise
                        traceback.print_exc()
                        return RESTART_AFTER_OOM
            remaining = busy
            if remaining:
                print(f"Waiting for {len(remaining)} in-flight sample(s)", flush=True)
                time.sleep(15)
        if deferred:
            print(f"Unfinished {journal.group} samples: {', '.join(deferred)}", flush=True)
            return UNFINISHED if final_pass else START_FINAL_PASS
        print(f"COMPLETE RUN {journal.run.name}/{journal.group}", flush=True)
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, choices=parallel.RUNS)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--verify-weight-bytes", action="store_true")
    parser.add_argument("--attempt", choices=("main", "final"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.attempt:
        return run_attempt(args)

    command = [sys.executable, "-B", "-u", __file__, *sys.argv[1:], "--attempt"]
    phase = "main"
    while True:
        result = subprocess.run([*command, phase], check=False)
        if result.returncode == RESTART_AFTER_OOM:
            print("Sample OOM. Restarting in 30 seconds.", flush=True)
            time.sleep(30)
        elif result.returncode == START_FINAL_PASS and phase == "main":
            print("Main pass finished. Retrying deferred samples once.", flush=True)
            phase = "final"
        else:
            return result.returncode if result.returncode >= 0 else 128 - result.returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
