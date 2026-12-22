"""Get allowed Docker image IDs from the actual, offline CPU image archive.

Docker can identify a loaded image by config, manifest or multi-platform
index. An export restricted to one platform may omit the original build ID.
Run this on the packaging host. No Docker daemon or extraction is required.
"""

import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path


def image_ids(path):
    with tarfile.open(path) as archive:

        def metadata(name, expected=None):
            member = archive.getmember(name)
            if not member.isfile() or member.size > 16 * 1024 * 1024:
                raise ValueError(f"Invalid metadata member {name}")
            data = archive.extractfile(member).read()
            digest = "sha256:" + hashlib.sha256(data).hexdigest()
            if expected is not None and digest != expected:
                raise ValueError(f"Incorrect descriptor digest for {name}")
            return json.loads(data), digest

        configs = set()
        entries, _ = metadata("manifest.json")
        for entry in entries:
            data, digest = metadata(entry["Config"])
            if data.get("os") == "linux" and data.get("architecture") == "amd64":
                configs.add(digest)
        if len(configs) != 1:
            raise ValueError("Export exactly one Linux amd64 image")
        config = configs.pop()
        ids = [config]
        if "index.json" not in archive.getnames():
            return ids  # Classic Docker save format.

        def visit(descriptor, depth):
            digest = descriptor["digest"]
            if depth > 4 or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
                raise ValueError("Unexpected OCI descriptor")
            data, _ = metadata("blobs/sha256/" + digest[7:], digest)
            if "manifests" in data:
                matches = [visit(item, depth + 1) for item in data["manifests"]]
                matched = any(matches)
            else:
                matched = data.get("config", {}).get("digest") == config
            if matched and digest not in ids:
                ids.append(digest)
            return matched

        index, _ = metadata("index.json")
        for item in index["manifests"]:
            visit(item, 0)
        if len(ids) == 1:
            raise ValueError("OCI index does not contain the Linux amd64 image")
        return ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    for image_id in image_ids(parser.parse_args().archive):
        print(image_id)
