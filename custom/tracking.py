"""MLflow helpers: experiment/parent-run management, safe logging, code hashing.

CLI:
  python -m custom.tracking parent --config custom/configs/lodo_M.yaml   -> prints parent run id
"""
import argparse
import hashlib
import os
import warnings
from pathlib import Path

import yaml

from custom.paths import FLIP_ROOT, MLFLOW_DIR, MLFLOW_URI

def experiment_name(cfg_or_protocol, family=None):
    """MLflow experiment: '<family>/<protocol>', e.g. FLIP-MCL/LODO or DINO/LODO."""
    if isinstance(cfg_or_protocol, dict):
        family, protocol = cfg_or_protocol.get("family", "FLIP-MCL"), cfg_or_protocol["protocol"]
    else:
        protocol = cfg_or_protocol
    return f"{family or 'FLIP-MCL'}/{protocol}"


def tracking_uri():
    return os.environ.get("MLFLOW_TRACKING_URI", MLFLOW_URI)


def server_alive(uri=None):
    import urllib.request
    uri = uri or tracking_uri()
    if not uri.startswith("http"):
        return True
    try:
        with urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def init_mlflow():
    """Point mlflow at the server; fall back to the local sqlite store if the server is down."""
    import mlflow
    uri = tracking_uri()
    if not server_alive(uri):
        uri = f"sqlite:///{MLFLOW_DIR / 'mlflow.db'}"
        warnings.warn(f"MLflow server not reachable -> logging directly to {uri}")
        MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    return mlflow


def get_experiment_id(cfg):
    mlflow = init_mlflow()
    name = experiment_name(cfg)
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        return mlflow.create_experiment(name)
    return exp.experiment_id


def code_hash():
    h = hashlib.sha256()
    files = sorted((FLIP_ROOT / "custom").rglob("*.py")) + [FLIP_ROOT / "prompt_templates.py"]
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def get_or_create_parent(cfg):
    """One parent run per config (e.g. LODO target=M); seeds attach as nested children."""
    mlflow = init_mlflow()
    from mlflow.tracking import MlflowClient
    client = MlflowClient()
    exp_id = get_experiment_id(cfg)
    q = f"tags.parent_key = '{cfg['name']}' and tags.role = 'parent'"
    found = client.search_runs([exp_id], filter_string=q, order_by=["attributes.start_time DESC"], max_results=1)
    if found:
        return found[0].info.run_id
    run = client.create_run(exp_id, run_name=cfg["name"], tags={
        "parent_key": cfg["name"], "role": "parent", "protocol": cfg["protocol"],
        "target": str(cfg.get("target", "all")), "sources": ",".join(cfg["sources"]),
        "code_hash": code_hash()})
    for k, v in flatten(cfg).items():
        client.log_param(run.info.run_id, k, v)
    client.set_terminated(run.info.run_id)
    return run.info.run_id


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (list, tuple)):
            out[key] = ",".join(map(str, v))
        else:
            out[key] = v
    return out


def safe_key(k):
    return k.replace("@", "_at_").replace("%", "pct")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["parent"])
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    print(get_or_create_parent(cfg))


if __name__ == "__main__":
    main()
