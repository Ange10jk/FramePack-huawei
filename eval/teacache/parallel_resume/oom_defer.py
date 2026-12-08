"""Restart after an OOM and retry that video after the rest of the round."""
import sys

from worker import main


if __name__ == "__main__":
    sys.exit(main("defer"))
