import sys
from pathlib import Path
import os

# Keep test output lightweight and avoid slowing down due to INFO-level logs.
os.environ.setdefault("BRAIN_SIM_LOGLEVEL", "WARNING")

# Ensure local package import works without installation
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
