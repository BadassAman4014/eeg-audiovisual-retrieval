"""Upload staged model weights, features, and score matrices to Hugging Face Hub."""
from __future__ import annotations

import argparse
from pathlib import Path

from eeg_av_retrieval.hub import push_to_hub

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True, help="Target HF repo ID, e.g. <username>/eeg-audiovisual-retrieval")
    ap.add_argument("--public", action="store_true", help="Create/upload as public repo (default: private)")
    ap.add_argument("--message", default="Upload eeg-audiovisual-retrieval weights, features, and scores")
    args = ap.parse_args()

    url = push_to_hub(ROOT, args.repo_id, private=not args.public, commit_message=args.message)
    print(f"Uploaded to: {url}")


if __name__ == "__main__":
    main()
