"""Fetch the trained model weights from this repository's GitHub release.

The weights are not stored in git. Run this once after cloning, from the
backend directory:

    python download_models.py

The emotion model is published in four parts to stay under the release upload
limit; this script joins them in order. Every finished file is checked against
backend/SHA256SUMS.txt and the script exits non-zero if anything is wrong.
"""

import hashlib
import os
import sys
import urllib.request

REPO = "alaaawael/Speech-Emotion-Detection"
BASE = f"https://github.com/{REPO}/releases/latest/download"

# final path -> release asset names in order (one name, or the parts to join)
ASSETS = {
    "emotion_model_high_accuracy.h5": [
        "emotion_model_high_accuracy.h5.part1",
        "emotion_model_high_accuracy.h5.part2",
        "emotion_model_high_accuracy.h5.part3",
        "emotion_model_high_accuracy.h5.part4",
    ],
    "speaker_model.h5": ["speaker_model.h5"],
}

HERE = os.path.dirname(os.path.abspath(__file__))


def expected_hashes():
    hashes = {}
    with open(os.path.join(HERE, "SHA256SUMS.txt")) as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            digest, path = line.split(None, 1)
            hashes[path.strip()] = digest
    return hashes


def fetch(url):
    with urllib.request.urlopen(url) as response:
        return response.read()


def main():
    hashes = expected_hashes()
    failed = []
    for rel_path, parts in ASSETS.items():
        dest = os.path.join(HERE, rel_path)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        expected = hashes.get(rel_path)
        if not expected:
            failed.append((rel_path, "no sha256 recorded in SHA256SUMS.txt"))
            continue
        if os.path.exists(dest):
            with open(dest, "rb") as handle:
                if hashlib.sha256(handle.read()).hexdigest() == expected:
                    print(f"have    {rel_path}")
                    continue
        print(f"fetch   {rel_path} ({len(parts)} file{'s' if len(parts) > 1 else ''})")
        try:
            data = b"".join(fetch(f"{BASE}/{name}") for name in parts)
        except Exception as exc:
            failed.append((rel_path, str(exc)))
            print(f"failed  {rel_path}: {exc}")
            continue
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected:
            failed.append((rel_path, f"sha256 {digest} does not match {expected}"))
            print(f"failed  {rel_path}: sha256 mismatch")
            continue
        with open(dest, "wb") as handle:
            handle.write(data)
        print(f"ok      {rel_path} ({len(data)} bytes, sha256 verified)")

    if failed:
        print(f"\n{len(failed)} of {len(ASSETS)} model files did not arrive:")
        for rel_path, reason in failed:
            print(f"  {rel_path}: {reason}")
        return 1
    print(f"\nAll {len(ASSETS)} model files in place and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
