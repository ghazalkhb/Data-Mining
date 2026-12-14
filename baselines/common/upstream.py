"""Load an unmodified, integrity-checked snapshot instead of reimplementing AIDE."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "third_party" / "aideml"


def load_upstream():
    manifest = json.loads((VENDOR / "UPSTREAM.json").read_text())
    for name, digest in manifest["files"].items():
        if hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"upstream snapshot modified: {name}")
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    import aide

    if Path(aide.__file__).resolve() != VENDOR / "aide" / "__init__.py":
        raise RuntimeError("another aide installation was imported")
    return manifest
