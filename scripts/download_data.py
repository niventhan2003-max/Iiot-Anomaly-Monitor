"""Download the SKAB dataset (v0.9) into data/raw/.

Source: https://github.com/waico/SKAB  (GPL-3.0)

Tries `git clone` first (if git is installed), then falls back to the
GitHub zip archive.
"""
import io
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`
from iiot_ad.config import DATA_URL, RAW_DIR, ZIP_URL  # noqa: E402

REPO = DATA_URL + ".git"
FOLDERS = ["anomaly-free", "valve1", "valve2", "other"]


def via_git() -> bool:
    if shutil.which("git") is None:
        return False
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(["git", "clone", "--depth", "1", "-q", REPO, tmp],
                                capture_output=True, text=True)
        if result.returncode != 0:
            print("git clone failed, trying zip download:", result.stderr.strip())
            return False
        for folder in FOLDERS:
            shutil.copytree(Path(tmp) / "data" / folder, RAW_DIR / folder, dirs_exist_ok=True)
    return True


def via_zip():
    print(f"Downloading {ZIP_URL} ...")
    with urllib.request.urlopen(ZIP_URL) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    for member in archive.namelist():
        parts = Path(member).parts  # SKAB-master/data/<folder>/<file>.csv
        if len(parts) == 4 and parts[1] == "data" and parts[2] in FOLDERS and member.endswith(".csv"):
            target = RAW_DIR / parts[2] / parts[3]
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def main():
    if all((RAW_DIR / f).exists() for f in FOLDERS):
        print(f"Data already present in {RAW_DIR}")
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not via_git():
        via_zip()
    n = sum(1 for _ in RAW_DIR.rglob("*.csv"))
    print(f"Saved {n} CSV files to {RAW_DIR}")


if __name__ == "__main__":
    main()
