import argparse
import json
import os
import platform
import tempfile
import uuid
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np

from src.database import build_database
from src.ingest import DEFAULT_SNAPSHOT, archive_snapshot, file_hash
from src.modeling import predict_dollars, train_model


def run_pipeline(data_dir, snapshot=DEFAULT_SNAPSHOT):
    data_dir = Path(data_dir)
    raw_dir, manifest = archive_snapshot(data_dir, snapshot)
    runs_dir = data_dir / "runs"
    runs_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data_dir, prefix="working-") as temporary:
        output = Path(temporary) / "result"
        output.mkdir()
        print("Cleaning data and running SQL...", flush=True)
        features, quality, findings = build_database(raw_dir, output, snapshot)
        print("Training and evaluating the price models...", flush=True)
        model, evaluation, predictions = train_model(features)
        joblib.dump(model, output / "model.joblib", compress=3)
        reloaded = joblib.load(output / "model.joblib")
        sample = features.head(5)
        if not np.allclose(
            predict_dollars(model["pipeline"], sample, model["price_range"]),
            predict_dollars(reloaded["pipeline"], sample, reloaded["price_range"]),
        ):
            raise ValueError("Saved model predictions changed after reloading.")
        predictions.to_csv(output / "test_predictions.csv", index=False)
        run_name = snapshot + "-" + uuid.uuid4().hex[:12]
        report = {
            "snapshot": snapshot,
            "run": run_name,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "source": manifest,
            "quality": quality,
            "model": evaluation,
            "software": {
                "python": platform.python_version(),
                **{
                    name: version(name)
                    for name in [
                        "pandas",
                        "duckdb",
                        "numpy",
                        "scipy",
                        "scikit-learn",
                        "joblib",
                        "pyarrow",
                    ]
                },
            },
            "files": {path.name: file_hash(path) for path in output.iterdir() if path.is_file()},
        }
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        # Publish a complete folder, then change one pointer. Failed runs keep the previous result.
        output.rename(runs_dir / run_name)
        pointer = Path(temporary) / "current.json"
        pointer.write_text(json.dumps({"run": run_name}) + "\n")
        os.replace(pointer, data_dir / "current.json")
    print(findings["market_summary"].to_string(index=False), flush=True)
    print(json.dumps(evaluation, indent=2), flush=True)
    print(f"Results saved to {runs_dir / run_name}", flush=True)
    return runs_dir / run_name


def current_result(data_dir):
    data_dir = Path(data_dir)
    pointer = data_dir / "current.json"
    if not pointer.exists():
        return None
    run_name = json.loads(pointer.read_text())["run"]
    if Path(run_name).name != run_name:
        raise ValueError("Invalid result folder in current.json.")
    return data_dir / "runs" / run_name


def main():
    parser = argparse.ArgumentParser(
        description="Process a real San Diego snapshot and train its price model."
    )
    parser.add_argument("--snapshot", default=DEFAULT_SNAPSHOT)
    parser.add_argument("--data-dir", type=Path, default=Path(os.getenv("AIRBNB_DATA", "data")))
    args = parser.parse_args()
    run_pipeline(args.data_dir, args.snapshot)


if __name__ == "__main__":
    main()
