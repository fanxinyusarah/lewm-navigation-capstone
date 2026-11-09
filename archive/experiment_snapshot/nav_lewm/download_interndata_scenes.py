"""Download a pre-registered subset of InternData-N1 scene archives.

The manifest is intentionally read before any training, so selecting a
manageable first-scale subset cannot depend on model outcomes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    repo_id = manifest["dataset"]
    revision = manifest["revision"]
    archive_prefix = manifest.get("archive_prefix", manifest["source_group"])

    args.output_root.mkdir(parents=True, exist_ok=True)
    for scene, expected_size in manifest["archive_sizes_bytes"].items():
        filename = f"{archive_prefix}/{scene}.tar.gz"
        destination = args.output_root / filename
        if destination.exists() and destination.stat().st_size == expected_size:
            print(f"already present: {filename}", flush=True)
            continue

        downloaded = Path(
            hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                filename=filename,
                local_dir=args.output_root,
            )
        )
        if downloaded.stat().st_size != expected_size:
            raise RuntimeError(
                f"size mismatch for {filename}: expected {expected_size}, "
                f"got {downloaded.stat().st_size}"
            )
        print(f"downloaded: {filename}", flush=True)


if __name__ == "__main__":
    main()
