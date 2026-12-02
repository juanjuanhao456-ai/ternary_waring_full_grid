"""Build a small, reproducible AutoDL archive for the nine-case pilot."""

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = "full_grid_pilot9"
OUTPUT = ROOT / "dist" / f"{NAME}.zip"


def main() -> None:
    manifest = json.loads((ROOT / "data" / "v1" / "manifest.json").read_text(encoding="utf-8"))
    ids = [case_id for case_id in manifest["pilot_ids"] if "_generic_" in case_id]
    if len(ids) != 9:
        raise RuntimeError("Expected nine selected generic cases")
    files = [ROOT / "requirements.txt", ROOT / "data" / "v1" / "manifest.json",
             ROOT / "experiments" / "v1" / "run_pilot.py",
             ROOT / "experiments" / "v1" / "audit_pilot.py",
             ROOT / "experiments" / "v1" / "AUTODL_PILOT.md"]
    files.extend(sorted((ROOT / "src").rglob("*.py")))
    files.extend(ROOT / "data" / "v1" / "inputs" / f"{case_id}.json" for case_id in ids)
    for case_id in ids:
        path = ROOT / "data" / "v1" / "inputs" / f"{case_id}.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["input_sha256"][case_id]:
            raise RuntimeError(f"Frozen input changed: {case_id}")
    OUTPUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6) as archive:
        for path in files:
            archive.write(path, f"{NAME}/{path.relative_to(ROOT).as_posix()}")
    with zipfile.ZipFile(OUTPUT) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(files):
            raise RuntimeError("Archive failed validation")
        for path in files:
            inside = f"{NAME}/{path.relative_to(ROOT).as_posix()}"
            if archive.read(inside) != path.read_bytes():
                raise RuntimeError(f"Archive content mismatch: {inside}")
    print(json.dumps({"archive": str(OUTPUT), "files": len(files),
                      "pilot_cases": len(ids), "bytes": OUTPUT.stat().st_size},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
