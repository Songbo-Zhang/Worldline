"""Compare two captured LIBERO episodes without running a model or simulator."""

import argparse
import json
from pathlib import Path


def compare(reference: Path, candidate: Path) -> dict:
    left, right = [json.loads((episode / "result.json").read_text()) for episode in (reference, candidate)]
    identity = ("suite", "task_id", "init_index", "init_sha256", "bddl_sha256", "seed")
    if any(left[field] != right[field] for field in identity):
        raise ValueError("recordings must use the same task, initial state and seed")
    traces = [
        [json.loads(line) for line in (episode / "trace.jsonl").read_text().splitlines()]
        for episode in (reference, candidate)
    ]

    def motion(rows):
        return [(row["action"], row["control_trace"], row["proprioception"], row["success"]) for row in rows]

    def images(rows):
        return [image["sha256"] for row in rows for image in row["request_images"]]

    original, alternative = map(images, traces)
    return {
        "case": [left[field] for field in identity[:3]],
        "outcomes": [row["outcome"] for row in (left, right)],
        "identical_control": motion(traces[0]) == motion(traces[1]),
        "image_counts": [len(original), len(alternative)],
        "matching_image_hashes": sum(a == b for a, b in zip(original, alternative, strict=False)),
        "duration_s": [row["duration_s"] for row in (left, right)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate)))


if __name__ == "__main__":
    main()
