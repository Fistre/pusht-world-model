"""Default locations for local replay and separately distributed artifacts."""
from data import ARTIFACTS, DATA, LABELS

CHECKPOINTS = ARTIFACTS / "checkpoints"
VIEWS = ARTIFACTS / "views"
AUX = CHECKPOINTS / "aux.pt"
FM = CHECKPOINTS / "teacher.pt"
PEAK_RANKS = LABELS / "archived_peak_ranks.npz"
PHYSICS = LABELS / "heldout_physics.npz"
RGB_PANEL = LABELS / "validation_windows.json"
