"""Resume the formal TeaCache Slow run with one worker per NPU."""

import parallel


def main():
    # Register this run for this entry point without changing the deployed runner.
    parallel.RUNS = {"teacache_slow": ("f1-i2v-20261112-200434", "experiments")}
    parallel.main()


if __name__ == "__main__":
    main()
