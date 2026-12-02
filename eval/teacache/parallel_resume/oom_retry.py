"""Run one parallel worker and restart its process after a detected OOM."""

import argparse
import subprocess
import sys
import time
import traceback

import parallel


OOM_EXIT = 75


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=parallel.RUNS, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--verify-weight-bytes", action="store_true")
    parser.add_argument("--attempt", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.attempt:
        run = parallel.open_run(args.group)
        runner = run[0]
        try:
            parallel.run_worker(*run, args)
        except Exception as error:
            if not runner.is_oom(error):
                raise
            traceback.print_exc()
            return OOM_EXIT
        return 0

    command = [sys.executable, "-B", "-u", __file__, *sys.argv[1:], "--attempt"]
    delay = 30
    while True:
        result = subprocess.run(command, check=False)
        if result.returncode != OOM_EXIT:
            return result.returncode if result.returncode >= 0 else 128 - result.returncode
        print(f"{args.group}: OOM detected. Restarting in {delay} seconds.", flush=True)
        time.sleep(delay)
        delay = min(300, delay * 2)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
