"""Install an externally provisioned private model bundle at Render build time."""

import hashlib
import io
import os
import zipfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

FILES = {"manifest.json", "lightgbm.txt", "xgboost.ubj"}
MAX_BYTES = 32 * 1024 * 1024


def main() -> None:
    url = os.environ["FRAUD_ENSEMBLE_BUNDLE_URL"]
    expected = os.environ["FRAUD_ENSEMBLE_BUNDLE_SHA256"]
    if urlsplit(url).scheme != "https":
        raise ValueError("Ensemble bundle must be fetched over HTTPS.")
    try:
        with urlopen(url, timeout=60) as response:
            content = response.read(MAX_BYTES + 1)
    except OSError:
        raise SystemExit("Could not fetch the configured ensemble bundle.") from None
    if len(content) > MAX_BYTES or hashlib.sha256(content).hexdigest() != expected:
        raise ValueError("Ensemble bundle exceeds the size limit or failed its integrity check.")
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        members = archive.infolist()
        if len(members) != len(FILES) or {member.filename for member in members} != FILES:
            raise ValueError("Ensemble bundle has unexpected files.")
        if sum(member.file_size for member in members) > MAX_BYTES:
            raise ValueError("Uncompressed ensemble bundle exceeds the size limit.")
        output = Path(os.environ.get("FRAUD_ENSEMBLE_PATH", "artifacts/ensemble_serving"))
        output.mkdir(parents=True, exist_ok=True)
        for name in sorted(FILES):
            (output / name).write_bytes(archive.read(name))


if __name__ == "__main__":
    main()
