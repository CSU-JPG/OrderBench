"""Score fifth-frame prediction predictions against the shuffled manifest."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_next_frame import main


if __name__ == "__main__":
    raise SystemExit(main())
