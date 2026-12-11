"""tau2 reads TAU2_DATA_DIR once, when it is first imported; set it before any test module imports tau2."""

import os
from pathlib import Path

os.environ.setdefault("TAU2_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data" / "tau2-v2.0.0"))
