"""Offline PushT replay preparation and its independent image codec."""

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PUSHT_DATA_DIR", ROOT / "inputs/data"))
ARTIFACTS = Path(os.environ.get("PUSHT_ARTIFACTS", ROOT / "inputs/artifacts"))
LABELS = ARTIFACTS / "labels"
