"""Central paths for the custom FLIP-MCL pipeline.

The datasets folder defaults to <project>/datasets (the project folder holds code/FLIP and datasets/).
Override it with the environment variable FAS_DATASETS=/path/to/datasets.
"""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]          # .../Liveness Detection
FLIP_ROOT = Path(__file__).resolve().parents[1]        # .../code/FLIP
DATASETS = Path(os.environ.get("FAS_DATASETS", PROJECT / "datasets"))
PROCESSED = DATASETS / "processed"
MANIFESTS = PROCESSED / "manifests"
CROPS = PROCESSED / "crops"
RUNS = FLIP_ROOT / "runs"
MLFLOW_DIR = FLIP_ROOT / "mlflow"
MLFLOW_URI = "http://127.0.0.1:5000"

# Dataset short codes -> human names
DOMAINS = {
    "C": "CASIA-FASD",
    "M": "MSU-MFSD",
    "O": "OULU-NPU",
    "L": "LCC-FASD",
    "S": "SiW",
    "CA": "CelebA-Spoof",
    "I": "Replay-Attack (280 imgs)",
    "N": "NUAA",
    "W": "Wild videos",
}
