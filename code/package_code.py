"""Build a versioned code.zip for Kaggle without data, weights or caches."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build():
    dest = ROOT.parent / "code.zip"
    tmp = dest.with_suffix(".zip.part")
    checksums = {}
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.rglob("*")):
            if not path.is_file() or any(x.startswith(".") or x == "__pycache__" for x in path.relative_to(ROOT).parts):
                continue
            if path.suffix not in {".py", ".json", ".csv", ".txt", ".whl"}:
                continue
            name = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            archive.writestr(name, data)
            checksums[name] = hashlib.sha256(data).hexdigest()
        archive.writestr("SHA256SUMS.json", json.dumps(checksums, indent=2))
    tmp.replace(dest)
    print(f"{dest} contains {len(checksums)} checked files")


if __name__ == "__main__":
    build()
