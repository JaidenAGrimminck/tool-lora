from __future__ import annotations

import argparse
import json
from pathlib import Path

from tool_selection.schema import write_jsonl


DATASET_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
DATASET_REVISION = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
INPUT_FILE = "BFCL_v3_multiple.json"
ANSWER_FILE = "possible_answer/BFCL_v3_multiple.json"


def _download_jsonl(relative_path: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        revision=DATASET_REVISION,
        filename=relative_path,
    )
    return _read_jsonl(Path(path))


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def prepare(output: Path, source_dir: Path | None = None) -> None:
    if source_dir is None:
        examples = _download_jsonl(INPUT_FILE)
        answer_rows = _download_jsonl(ANSWER_FILE)
    else:
        examples = _read_jsonl(source_dir / INPUT_FILE)
        answer_rows = _read_jsonl(source_dir / ANSWER_FILE)
    answers = {row["id"]: row for row in answer_rows}
    normalized = []
    for example in examples:
        answer = answers[example["id"]]
        ground_truth = answer["ground_truth"]
        expected_tools = list(dict.fromkeys(next(iter(call)) for call in ground_truth))
        turns = example["question"]
        if len(turns) != 1 or len(turns[0]) != 1 or turns[0][0]["role"] != "user":
            raise ValueError(f"unexpected BFCL question shape for {example['id']}")
        normalized.append(
            {
                "id": example["id"],
                "query": turns[0][0]["content"],
                "tools": example["function"],
                "expected_tools": expected_tools,
                "metadata": {
                    "source": DATASET_REPO,
                    "source_revision": DATASET_REVISION,
                    "source_split": "BFCL_v3_multiple",
                },
            }
        )
    write_jsonl(output, normalized)
    print(f"wrote {len(normalized)} examples to {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="optional directory containing the two pinned BFCL source files",
    )
    args = parser.parse_args()
    prepare(args.output, args.source_dir)


if __name__ == "__main__":
    main()

