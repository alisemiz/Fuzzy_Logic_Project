"""Download the ten documented demo images from their original Kaggle datasets.

The images are intentionally excluded from GitHub. The committed CSV contains
their source paths and SHA-256 hashes, so an altered download is rejected.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_ROOT = PROJECT_ROOT / "demo_samples" / "sunum_10_ornek"
MANIFEST = DEMO_ROOT / "ornek_listesi.csv"
SOURCES = {
    "DB1": ("sachinkumar413/covid-pneumonia-normal-chest-xray-images", 1),
    "DB2": ("jakeshbohaju/brain-tumor", 3),
}
MAX_IMAGE_BYTES = 20 * 1024 * 1024


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    with MANIFEST.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 10:
        raise ValueError("The demo manifest must contain exactly ten rows")

    for row in rows:
        dataset = row["veri_kumesi"]
        if dataset not in SOURCES:
            raise ValueError(f"Unknown dataset: {dataset}")
        relative = Path(row["dosya"])
        target = (DEMO_ROOT / relative).resolve()
        if not target.is_relative_to(DEMO_ROOT.resolve()) or relative.parts[0] != dataset:
            raise ValueError(f"Unsafe target path: {relative}")
        expected = row["sha256"].lower()
        if target.is_file():
            if digest(target.read_bytes()) != expected:
                raise ValueError(f"Existing file has the wrong SHA-256: {target}")
            print(f"OK: {relative}")
            continue

        slug, version = SOURCES[dataset]
        source_path = row["kaynak_dosyasi"]
        url = (
            f"https://www.kaggle.com/api/v1/datasets/download/{slug}/"
            f"{quote(source_path, safe='')}?datasetVersionNumber={version}"
        )
        with urlopen(url, timeout=60) as response:
            data = response.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError(f"Image exceeds the size limit: {relative}")
        if digest(data) != expected:
            raise ValueError(f"Downloaded file does not match the recorded SHA-256: {relative}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".part")
        try:
            temporary.write_bytes(data)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Downloaded: {relative}")

    print("Ten verified demo images are ready in", DEMO_ROOT)


if __name__ == "__main__":
    main()
