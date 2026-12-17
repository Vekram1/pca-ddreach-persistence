"""Retrieve the pinned upstream dependencies and check their Git blob IDs."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text())
(root / "hover").mkdir(exist_ok=True)
for entry in manifest["files"]:
    path = root / "hover" / entry["file"]
    url = entry["display_url"].replace("github.com/", "raw.githubusercontent.com/").replace("/blob/", "/")
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            data = response.read()
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != entry["sha"]:
        raise ValueError(f"Unexpected Git blob for {path.name}")
    if not path.exists():
        path.write_bytes(data)
    print("Verified", path.name)
