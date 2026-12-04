"""Build D2L tool-selection training data from Nemotron and Toucan.

Each output row is one training example in the format ``train.py`` reads:
  context    the tool catalog (hypernetwork input), rendered as in evaluation
  prompts    [query-only prompt + user request]   (what the adapted model sees)
  responses  [exact name of the correct tool]

Pipeline:
  1. Extract (query, catalog, correct tool) from each conversation. The correct tool
     is the first tool the assistant calls in reply to the first user message.
  2. Remove anything overlapping the official evaluation set: tools with the same
     name or a near-identical description, and identical queries.
  3. Grow each catalog to 4 / 8 / 16 / 24 tools with distractors from other
     conversations, half "hard" (lexically similar), half random, mirroring the
     evaluation's hard_named / random_anonymous families.
  4. Rename tools to tool_a, tool_b, ... for half of the examples (anonymous).
  5. Hold out every example whose correct tool is in a random 2% of tools as a
     validation split of never-trained-on tools.

Example (Perlmutter login node):
    .venv/bin/python -m tool_selection.prepare_train_data \
        --eval-dir $PSCRATCH/tool-lora-data/eval \
        --out-dir data/raw_datasets/tool_sel_v2
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import string
import tempfile
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from tool_selection.adapter_prompts import (
    ADAPTER_PROMPT_VERSION,
    render_adapter_context,
    render_adapter_prompt,
)
from tool_selection.jamal_data import EVAL_FILES, load_eval_file

CATALOG_SIZES = (4, 8, 16, 24)
UTILITY_SUFFIXES = ("ping", "health_check", "healthcheck", "health")
STOPWORDS = frozenset(
    "a an and are as at be by for from get if in into is it its of on or set "
    "that the this to tool use used uses using with you your".split()
)
NEAR_DUP_JACCARD = 0.8
MAX_CONTEXT_CHARS = 24_000  # ~6k tokens; keeps 24-tool catalogs within the encoder
MAX_QUERY_CHARS = 2_000
SOURCES = {
    "nemotron": ("nvidia/Nemotron-Post-Training-Dataset-v1", None, "tool_calling"),
    "toucan": ("Agent-Ark/Toucan-1.5M", "SFT", "train"),
}


@dataclass
class Example:
    source: str
    uid: str
    query: str
    tools: list[dict[str, Any]]
    label: str


# --------------------------------------------------------------------- extraction


def _loads(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _clean_catalog(tools: Any) -> list[dict[str, Any]] | None:
    """Keep well-formed function tools; None if names collide ambiguously."""
    if not isinstance(tools, list) or not tools:
        return None
    seen: dict[str, str] = {}
    cleaned = []
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        name = fn.get("name") if isinstance(fn, dict) else None
        if not isinstance(name, str) or not name.strip():
            return None
        key = json.dumps(tool, sort_keys=True)
        if name in seen:
            if seen[name] != key:
                return None  # same name, different definitions: ambiguous
            continue  # exact duplicate: keep one
        seen[name] = key
        cleaned.append({"type": "function", "function": fn})
    return cleaned


def extract_nemotron(row: dict[str, Any]) -> tuple[Example | None, str]:
    metadata = _loads(row.get("metadata")) or {}
    tools = _clean_catalog(metadata.get("tools"))
    if tools is None:
        return None, "bad_catalog"
    messages = _loads(row.get("messages")) or []
    if not messages or messages[0].get("role") != "user":
        return None, "no_leading_user"
    users = 0
    for message in messages:
        if message.get("role") == "user":
            users += 1
            if users > 1:
                return None, "call_after_followup"
        calls = message.get("tool_calls") or []
        if calls:
            label = calls[0].get("function", {}).get("name")
            return _finish("nemotron", row.get("uuid"), messages[0].get("content"), tools, label)
    return None, "no_tool_call"


def extract_toucan(row: dict[str, Any]) -> tuple[Example | None, str]:
    tools = _clean_catalog(_loads(row.get("tools")))
    if tools is None:
        return None, "bad_catalog"
    messages = _loads(row.get("messages")) or []
    if not messages or messages[0].get("role") != "user":
        return None, "no_leading_user"
    users = 0
    for message in messages:
        role = message.get("role")
        if role == "user":
            users += 1
            if users > 1:
                return None, "call_after_followup"
        if role == "tool_call":
            content = message.get("content")
            try:
                call = ast.literal_eval(content) if isinstance(content, str) else content
            except (ValueError, SyntaxError):
                return None, "unparsable_call"
            label = call.get("name") if isinstance(call, dict) else None
            targets = [t.strip() for t in str(row.get("target_tools") or "").split(",") if t.strip()]
            if not isinstance(label, str) or not any(label.endswith(t) for t in targets):
                return None, "first_call_not_target"
            return _finish("toucan", row.get("uuid"), messages[0].get("content"), tools, label)
    return None, "no_tool_call"


def _finish(source, uid, query, tools, label) -> tuple[Example | None, str]:
    names = [t["function"]["name"] for t in tools]
    if not isinstance(label, str) or label not in names:
        return None, "label_not_in_catalog"
    if label.lower().endswith(UTILITY_SUFFIXES):
        return None, "utility_label"
    if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_CHARS:
        return None, "bad_query"
    return Example(source, str(uid), query.strip(), tools, label), "ok"


# --------------------------------------------------------------- eval overlap


def _normalize(text: str) -> str:
    """NFKC, casefold, every Unicode punctuation/symbol -> space, collapse spaces."""
    text = unicodedata.normalize("NFKC", text or "").casefold()
    text = "".join(
        " " if unicodedata.category(ch)[0] in "PS" else ch for ch in text
    )
    return " ".join(text.split())


def _stem(word: str) -> str:
    """Light suffix stripping so 'calculates'/'tweets'/'querying' match their stems."""
    for suffix, repl in (("ies", "y"), ("ing", ""), ("es", ""), ("ed", ""), ("s", "")):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            word = word[: -len(suffix)] + repl
            break
    return word[:-1] if len(word) > 4 and word.endswith("e") else word


def _tokens(text: str) -> set[str]:
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text or "")
    words = re.split(r"[^0-9a-z]+", _normalize(text))
    return {_stem(w) for w in words if len(w) > 1 and w not in STOPWORDS}


def _norm_name(name: str) -> str:
    """'triangle.area', 'Triangle-Area' and 'triangle_area' all map to 'triangle_area'."""
    name = unicodedata.normalize("NFKC", name or "").casefold()
    return re.sub(r"[^0-9a-z]+", "_", name).strip("_")


class EvalOverlap:
    """Detects training tools/queries that duplicate the official evaluation set."""

    @classmethod
    def from_eval_dir(cls, eval_dir: Path) -> "EvalOverlap":
        return cls(record for name in EVAL_FILES for record in load_eval_file(eval_dir, name))

    def __init__(self, records):
        self.names: set[str] = set()
        self.descriptions: set[str] = set()
        self.queries: set[str] = set()
        desc_tokens: list[set[str]] = []
        self._desc_list: list[str] = []
        self._cache: dict[str, dict[str, str] | None] = {}
        for record in records:
            self.queries.add(_normalize(record.query))
            for tool in record.tools:
                fn = tool["function"]
                if not record.file.startswith("random_anonymous"):
                    self.names.add(_norm_name(fn["name"]))
                desc = _normalize(fn.get("description", ""))
                if desc and desc not in self.descriptions:
                    self.descriptions.add(desc)
                    self._desc_list.append(desc)
                    desc_tokens.append(_tokens(desc))
        self._desc_tokens = desc_tokens
        self._index: dict[str, list[int]] = defaultdict(list)
        for i, toks in enumerate(desc_tokens):
            for tok in toks:
                self._index[tok].append(i)

    def match(self, tool: dict[str, Any]) -> dict[str, str] | None:
        """Evidence that `tool` duplicates an evaluation tool, or None. Cached."""
        key = _tool_key(tool)
        if key not in self._cache:
            self._cache[key] = self._match(tool)
        return self._cache[key]

    def _match(self, tool: dict[str, Any]) -> dict[str, str] | None:
        fn = tool["function"]
        if _norm_name(fn["name"]) in self.names:
            return {"rule": "same_name", "train_name": fn["name"], "eval": _norm_name(fn["name"])}
        desc = _normalize(fn.get("description", ""))
        if not desc:
            return None
        if desc in self.descriptions:
            return {"rule": "same_description", "train_name": fn["name"], "eval": desc}
        toks = _tokens(desc)
        if not toks:
            return None
        shared: Counter[int] = Counter()
        for tok in toks:
            for i in self._index.get(tok, ()):
                shared[i] += 1
        for i, inter in sorted(shared.items()):
            union = len(toks) + len(self._desc_tokens[i]) - inter
            if union and inter / union >= NEAR_DUP_JACCARD:
                return {"rule": f"description_jaccard>={NEAR_DUP_JACCARD}",
                        "train_name": fn["name"], "train": desc, "eval": self._desc_list[i]}
        return None

    def tool_overlaps(self, tool: dict[str, Any]) -> bool:
        return self.match(tool) is not None

    def query_overlaps(self, query: str) -> bool:
        """Exact match, or an evaluation query embedded inside the training query."""
        q = _normalize(query)
        if q in self.queries:
            return True
        return any(len(e) >= 20 and e in q for e in self.queries)


# ------------------------------------------------------------ catalog building


def _tool_key(tool: dict[str, Any]) -> str:
    return json.dumps(tool, sort_keys=True)


class ToolPool:
    """All clean training tools, indexed by name/description tokens for hard negatives."""

    def __init__(self, examples: Iterable[Example]):
        self.tools: list[dict[str, Any]] = []
        seen: set[str] = set()
        for example in examples:
            for tool in example.tools:
                key = _tool_key(tool)
                if key not in seen:
                    seen.add(key)
                    self.tools.append(tool)
        self.index: dict[str, list[int]] = defaultdict(list)
        for i, tool in enumerate(self.tools):
            fn = tool["function"]
            for tok in _tokens(fn["name"]) | set(sorted(_tokens(fn.get("description", "")))[:20]):
                self.index[tok].append(i)
        # very common tokens make useless "hard" neighbours
        cap = max(50, len(self.tools) // 100)
        self.index = {t: ids for t, ids in self.index.items() if len(ids) <= cap}

    def hard_candidates(self, label_tool: dict[str, Any], rng: random.Random, k: int) -> list[int]:
        fn = label_tool["function"]
        scores: Counter[int] = Counter()
        for tok in _tokens(fn["name"]):
            for i in self.index.get(tok, ()):
                scores[i] += 2
        for tok in _tokens(fn.get("description", "")):
            for i in self.index.get(tok, ()):
                scores[i] += 1
        ranked = sorted(scores, key=lambda i: (-scores[i], i))[:k * 4]
        rng.shuffle(ranked)
        return ranked

    def random_candidates(self, rng: random.Random, k: int) -> list[int]:
        return rng.sample(range(len(self.tools)), min(len(self.tools), k * 3))


def build_example(
    example: Example, pool: ToolPool, rng: random.Random
) -> tuple[dict[str, Any] | None, str]:
    original = list(example.tools)
    label_tool = next(t for t in original if t["function"]["name"] == example.label)
    others = [t for t in original if t is not label_tool]
    target = rng.choice(CATALOG_SIZES)
    target = max(target, min(len(original), CATALOG_SIZES[-1]))
    target = next(s for s in CATALOG_SIZES if s >= target)
    if len(others) > target - 1:
        others = rng.sample(others, target - 1)

    hard = rng.random() < 0.5
    names = {t["function"]["name"] for t in others} | {example.label}
    keys = {_tool_key(t) for t in others} | {_tool_key(label_tool)}
    needed = target - 1 - len(others)
    candidates = (
        pool.hard_candidates(label_tool, rng, needed) if hard else []
    ) + pool.random_candidates(rng, needed)
    for i in candidates:
        if needed <= 0:
            break
        tool = pool.tools[i]
        if tool["function"]["name"] in names or _tool_key(tool) in keys:
            continue
        others.append(tool)
        names.add(tool["function"]["name"])
        keys.add(_tool_key(tool))
        needed -= 1
    if needed > 0:
        return None, "pool_exhausted"

    tools = others + [label_tool]
    rng.shuffle(tools)
    while len(render_adapter_context(tools)) > MAX_CONTEXT_CHARS and len(tools) > 4:
        drop = rng.choice([t for t in tools if t is not label_tool])
        tools.remove(drop)
    if len(render_adapter_context(tools)) > MAX_CONTEXT_CHARS:
        return None, "catalog_too_long"

    anonymous = rng.random() < 0.5
    label = example.label
    if anonymous:
        renamed = []
        for position, tool in enumerate(tools):
            new_name = f"tool_{string.ascii_lowercase[position]}"
            if tool is label_tool:
                label = new_name
            fn = dict(tool["function"], name=new_name)
            renamed.append({"type": "function", "function": fn})
        tools = renamed

    tool_names = [t["function"]["name"] for t in tools]
    return {
        "context": render_adapter_context(tools),
        "prompts": [render_adapter_prompt(tool_names, example.query)],
        "responses": [label],
        "source": example.source,
        "uid": example.uid,
        "num_tools": len(tools),
        "anonymous": anonymous,
        "hard_distractors": hard,
        "original_label": example.label,
    }, "ok"


# ----------------------------------------------------------------------- audit


def audit(rows: Iterable[dict[str, Any]], overlap: EvalOverlap) -> dict[str, Any]:
    """Re-scan finished rows; any evaluation tool or query left in them is a leak."""
    leaks = []
    for row in rows:
        query = row["prompts"][0].split("User request: ", 1)[-1]
        if overlap.query_overlaps(query):
            leaks.append({"uid": row["uid"], "rule": "query"})
        for line in row["context"].splitlines():
            tool = json.loads(line)
            # anonymized names (tool_a, ...) are not evidence; check descriptions
            hit = overlap.match(tool) if not row["anonymous"] else overlap.match(
                {"type": "function", "function": dict(tool["function"], name="")}
            )
            if hit:
                leaks.append({"uid": row["uid"], **hit})
    return {"leaks": len(leaks), "examples": leaks[:20]}


# ------------------------------------------------------------------------ main


def _source_revisions(sources: list[str], overrides: list[str]) -> dict[str, str]:
    from huggingface_hub import HfApi

    revisions = {}
    for override in overrides:
        source, _, revision = override.partition("=")
        if source not in sources or source in revisions or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            raise ValueError(f"expected one SOURCE=FULL_SHA per selected source: {override!r}")
        revisions[source] = revision.lower()
    api = HfApi()
    for source in sources:
        if source not in revisions:
            sha = api.dataset_info(SOURCES[source][0]).sha
            if not sha or not re.fullmatch(r"[0-9a-fA-F]{40}", sha):
                raise ValueError(f"could not resolve a full revision for {source}")
            revisions[source] = sha.lower()
    return revisions


def _load_rows(source: str, revision: str, limit: int | None) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    dataset, config, split = SOURCES[source]
    ds = load_dataset(dataset, config, split=split, revision=revision)
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    return ds


def _sample(bucket: dict[str, list[dict]], kind: str, item: dict, limit: int = 25) -> None:
    if len(bucket[kind]) < limit:
        bucket[kind].append(item)


def prepare(
    rows_by_source: dict[str, Iterable[dict[str, Any]]],
    overlap: EvalOverlap | None,
    seed: int,
    val_fraction: float,
) -> tuple[list[dict], list[dict], dict[str, Any]]:
    rng = random.Random(seed)
    stats: dict[str, Counter] = defaultdict(Counter)
    removed: dict[str, list[dict]] = defaultdict(list)
    extracted: list[Example] = []
    extractors = {"nemotron": extract_nemotron, "toucan": extract_toucan}
    sources = sorted(rows_by_source)
    for source in sources:
        for row in rows_by_source[source]:
            example, reason = extractors[source](row)
            if example is not None and overlap is not None:
                if overlap.query_overlaps(example.query):
                    _sample(removed, "eval_query_overlap",
                            {"source": source, "uid": example.uid, "query": example.query[:300]})
                    example, reason = None, "eval_query_overlap"
                else:
                    label_tool = next(
                        t for t in example.tools if t["function"]["name"] == example.label
                    )
                    hit = overlap.match(label_tool)
                    if hit:
                        _sample(removed, "eval_tool_overlap", {"source": source, "uid": example.uid, **hit})
                        example, reason = None, "eval_tool_overlap"
                    else:
                        kept = []
                        for t in example.tools:
                            hit = overlap.match(t)
                            if hit:
                                _sample(removed, "eval_distractor_removed",
                                        {"source": source, "uid": example.uid, **hit})
                            else:
                                kept.append(t)
                        stats[source]["eval_distractors_removed"] += len(example.tools) - len(kept)
                        example.tools = kept
            stats[source][reason] += 1
            if example is not None:
                extracted.append(example)

    # Hold out a random slice of correct-answer tools; their examples never train.
    def identity(name: str) -> str:
        return _norm_name(name) or unicodedata.normalize("NFKC", name).casefold()

    label_names = sorted({identity(e.label) for e in extracted})
    rng.shuffle(label_names)
    held_out = set(label_names[: int(len(label_names) * val_fraction)])

    train_examples = [e for e in extracted if identity(e.label) not in held_out]
    for example in train_examples:
        kept = [tool for tool in example.tools if identity(tool["function"]["name"]) not in held_out]
        stats[example.source]["held_out_distractors_removed"] += len(example.tools) - len(kept)
        example.tools = kept
    # Distractors come from the example's own dataset: Toucan names carry server
    # prefixes and Nemotron names do not, so mixing pools would let the model pick
    # the answer by naming style instead of by reading the catalog.
    pools = {
        source: ToolPool(e for e in train_examples if e.source == source)
        for source in sources
    }
    train, val = [], []
    for example in extracted:
        row, reason = build_example(example, pools[example.source], rng)
        stats["build"][reason] += 1
        if row is None:
            continue
        (val if identity(example.label) in held_out else train).append(row)

    summary = {
        "adapter_prompt_version": ADAPTER_PROMPT_VERSION,
        "seed": seed,
        "val_fraction": val_fraction,
        "train_examples": len(train),
        "val_examples": len(val),
        "pool_tools": {source: len(pool.tools) for source, pool in pools.items()},
        "held_out_label_tools": len(held_out),
        "filters": {k: dict(v) for k, v in stats.items()},
        "num_tools": dict(Counter(r["num_tools"] for r in train)),
        "anonymous_fraction": sum(r["anonymous"] for r in train) / max(1, len(train)),
        "hard_fraction": sum(r["hard_distractors"] for r in train) / max(1, len(train)),
        "by_source": dict(Counter(r["source"] for r in train)),
        "removed_samples": dict(removed),
    }
    return train, val, summary


def publish_dataset(out_dir: Path, eval_dir: Path, train: list[dict], val: list[dict],
                    summary: dict, overlap: EvalOverlap) -> None:
    import pandas as pd

    from tool_selection.verify_overlap_independent import verify_overlap

    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f"refusing to overwrite {out_dir}")
    if not train or not val:
        raise ValueError("train and val must both contain examples")
    summary["audit"] = {split: audit(rows, overlap) for split, rows in (("train", train), ("val", val))}
    leaks = sum(result["leaks"] for result in summary["audit"].values())
    if leaks:
        raise ValueError(f"AUDIT FAILED: {leaks} evaluation overlaps remain in the output")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out_dir.name}-", dir=out_dir.parent) as pending:
        stage = Path(pending) / out_dir.name
        stage.mkdir()
        for split, rows in (("train", train), ("val", val)):
            pd.DataFrame(rows).to_parquet(stage / f"{split}.parquet", index=False)
        summary["independent_audit"] = verify_overlap(eval_dir, stage)
        if summary["independent_audit"]["failed"]:
            raise ValueError("AUDIT FAILED: independent verifier found evaluation overlaps")
        samples = summary.pop("removed_samples")
        (stage / "removed_overlap_samples.json").write_text(
            json.dumps(samples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if out_dir.exists() or out_dir.is_symlink():
            raise FileExistsError(f"refusing to overwrite {out_dir}")
        stage.rename(out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", default=list(SOURCES), choices=SOURCES)
    parser.add_argument("--source-revision", action="append", default=[], metavar="SOURCE=FULL_SHA")
    parser.add_argument("--limit-per-source", type=int, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=5470)
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between 0 and 1 (exclusive)")
    if args.limit_per_source is not None and args.limit_per_source < 1:
        parser.error("--limit-per-source must be positive")
    if args.out_dir.exists() or args.out_dir.is_symlink():
        parser.error(f"refusing to overwrite {args.out_dir}")

    sources = sorted(set(args.sources))
    try:
        revisions = _source_revisions(sources, args.source_revision)
        overlap = EvalOverlap.from_eval_dir(args.eval_dir)
        rows = {source: _load_rows(source, revisions[source], args.limit_per_source) for source in sources}
        train, val, summary = prepare(rows, overlap, args.seed, args.val_fraction)
        summary["args"] = {key: str(value) if isinstance(value, Path) else value
                           for key, value in vars(args).items()}
        summary["sources"] = {
            source: dict(zip(("dataset", "config", "split", "revision"), (*SOURCES[source], revisions[source])))
            for source in sources
        }
        publish_dataset(args.out_dir, args.eval_dir, train, val, summary, overlap)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(summary, indent=2))
    print("AUDIT PASSED: published verified train/val splits")


if __name__ == "__main__":
    main()
