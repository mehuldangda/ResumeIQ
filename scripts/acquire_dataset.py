"""Download and verify the mandatory Kaggle Resume-Job Description Matching Dataset."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import zipfile

import pandas as pd
import requests

DATASET_URL = "https://www.kaggle.com/datasets/jainishkumar/resume-job-description-matching-dataset"
DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/jainishkumar/resume-job-description-matching-dataset"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "resume_job_description_matching_dataset"
REPORTS_DIR = PROJECT_ROOT / "reports"


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_license_info() -> str:
    """Attempt to read license metadata from the public Kaggle dataset page."""
    try:
        resp = requests.get(DATASET_URL, timeout=15)
        if resp.status_code == 200:
            match = re.search(r'"licenseName"\s*:\s*"([^"]+)"', resp.text)
            if match:
                return match.group(1)
    except Exception:
        pass
    return "Unspecified / Verify on Kaggle dataset page before public redistribution"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = RAW_DIR / "resume-job-description-matching-dataset.zip"
    if not zip_path.exists() or zip_path.stat().st_size == 0:
        resp = requests.get(DOWNLOAD_URL, timeout=60)
        resp.raise_for_status()
        zip_path.write_bytes(resp.content)

    csv_path = RAW_DIR / "resumeJD2_pairs.csv"
    if not csv_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(RAW_DIR)

    df = pd.read_csv(csv_path)
    license_name = fetch_license_info()

    files_manifest = []
    for f in sorted(RAW_DIR.iterdir()):
        if f.is_file():
            files_manifest.append(
                {
                    "filename": f.name,
                    "size_bytes": int(f.stat().st_size),
                    "sha256": sha256_file(f),
                }
            )

    manifest = {
        "source_url": DATASET_URL,
        "download_url": DOWNLOAD_URL,
        "download_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "license": license_name,
        "record_count": int(len(df)),
        "columns": list(df.columns),
        "files": files_manifest,
    }
    manifest_path = RAW_DIR / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
