"""Run the same command as python care.py train."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from care import main


if __name__ == "__main__":
    main(["train", *sys.argv[1:]])
