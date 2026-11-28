"""Download and unpack Loghub archives from Zenodo."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

ZENODO = "https://zenodo.org/records/8196385/files"
LOGHUB_FILES = {
    "HDFS_v1": f"{ZENODO}/HDFS_v1.zip?download=1",
    "BGL": f"{ZENODO}/BGL.zip?download=1",
}
# Loghub's 2,000-line samples with ground-truth templates, for parsing accuracy (protocol §6)
LOGHUB_2K = "https://raw.githubusercontent.com/logpai/loghub/master/{name}/{name}_2k.log_structured.csv"


def download(name: str, data_dir: str | Path) -> Path:
    """Download and unzip a Loghub dataset into ``data_dir/name``. Skips work already done."""
    if name not in LOGHUB_FILES:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(LOGHUB_FILES)}")
    target = Path(data_dir) / name
    target.mkdir(parents=True, exist_ok=True)
    zip_path = target / f"{name}.zip"
    if not zip_path.exists():
        print(f"downloading {name} ...")
        tmp = zip_path.with_suffix(".part")
        with urllib.request.urlopen(LOGHUB_FILES[name]) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        tmp.rename(zip_path)
    marker = target / ".unzipped"
    if not marker.exists():
        print(f"unzipping {zip_path.name} ...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(target)
        marker.touch()
    return target


def download_2k(name: str, data_dir: str | Path) -> Path:
    """Download Loghub's labelled 2,000-line sample of ``name`` (e.g. "HDFS", "BGL") into
    ``data_dir/loghub_2k``. Skipped if the file is already there."""
    target = Path(data_dir) / "loghub_2k" / f"{name}_2k.log_structured.csv"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {target.name} ...")
        tmp = target.with_suffix(".part")
        with urllib.request.urlopen(LOGHUB_2K.format(name=name)) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out)
        tmp.rename(target)
    return target


def find_file(root: str | Path, filename: str) -> Optional[Path]:
    """Return the first file called ``filename`` anywhere under ``root``, or None."""
    return next(Path(root).rglob(filename), None)
