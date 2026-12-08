"""Restart after an OOM and retry that video before moving on."""
import sys

from worker import main


if __name__ == "__main__":
    sys.exit(main("retry"))
