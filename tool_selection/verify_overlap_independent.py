"""Independent check that no evaluation tool or query leaked into the training data.

Deliberately shares no code with ``prepare_train_data.py``: its own normalization,
tokenization (NFKC, Unicode punctuation, light stemming), name-variant rules and
similarity search. Reads the finished parquet files and the frozen eval files.

Categories (FAIL = should be zero; REVIEW = inspect the examples by hand):
  FAIL   name_exact_ci         training tool name == eval name (case-insensitive, after
                               mapping . - / space to _), hard_named eval files only
  REVIEW name_suffix           training name ends with "<sep><eval name>" (server prefixes)
  FAIL   desc_exact            normalized description equality
  FAIL   desc_jaccard>=0.9     near-duplicate description (stemmed token Jaccard)
  REVIEW desc_jaccard>=0.8
  REVIEW desc_contains_eval    >=90% of an eval description's tokens (>=4 tokens) appear
                               in the training description (superset descriptions)
  FAIL   query_exact           normalized query equality
  FAIL   query_contains_eval   an eval query appears inside a training query
  REVIEW query_jaccard>=0.8
  FAIL   answer_is_eval_correct_tool  the training answer tool matches an eval
                               correct_tool (exact desc, Jaccard >= 0.8, or name)

Perlmutter:
    .venv/bin/python -m tool_selection.verify_overlap_independent \
        --eval-dir $PSCRATCH/tool-lora-data/eval \
        --data-dir data/raw_datasets/tool_sel_v1
Exit status 1 if any FAIL category is non-zero.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tool_selection.jamal_data import EVAL_FILES, load_eval_file

STOP = frozenset(
    "a an and are as at be by for from if in into is it its of on or that the this "
    "to with you your can will which what when where how all any".split()
)
ANON_NAME = re.compile(r"^tool_[a-z]{1,2}$")
MAX_EXAMPLES = 10
CANDIDATE_FLOOR = 0.5  # similarity search guarantees recall for containment >= this


# ----------------------------------------------------------------- normalization


def norm_text(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text).casefold()
    # drop every Unicode punctuation/symbol char (curly quotes, dashes, ...)
    text = "".join(
        " " if unicodedata.category(ch)[0] in "PS" else ch for ch in text
    )
    return " ".join(text.split())


def stem(word: str) -> str:
    for suffix in ("ing", "ies", "es", "ed", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            word = word[: -len(suffix)] + ("y" if suffix == "ies" else "")
            break
    return word[:-1] if len(word) > 4 and word.endswith("e") else word


def toks(text: str) -> frozenset[str]:
    return frozenset(stem(w) for w in norm_text(text).split() if w not in STOP and len(w) > 1)


def norm_name(name: Any) -> str:
    if not isinstance(name, str):
        return ""
    name = unicodedata.normalize("NFKC", name).casefold()
    return re.sub(r"[^0-9a-z]+", "_", name).strip("_")


def name_suffixes(nn: str) -> list[str]:
    parts = nn.split("_")
    return ["_".join(parts[i:]) for i in range(1, len(parts))]


# ------------------------------------------------------------- similarity index


class SetIndex:
    """Prefix-filtered inverted index over eval token sets.

    Every training set whose overlap with eval set E covers >= CANDIDATE_FLOOR of E
    shares at least one token with E's prefix (tokens ordered rarest first), so
    candidates are complete for Jaccard >= floor and containment >= floor.
    """

    def __init__(self, sets: list[frozenset[str]]):
        self.sets = sets
        df = Counter(t for s in sets for t in s)
        self.index: dict[str, list[int]] = defaultdict(list)
        for i, s in enumerate(sets):
            ordered = sorted(s, key=lambda t: (df[t], t))
            keep = len(s) - math.ceil(CANDIDATE_FLOOR * len(s)) + 1
            for t in ordered[:keep]:
                self.index[t].append(i)

    def best(self, s: frozenset[str]) -> tuple[float, int, float, int]:
        """(max jaccard, its id, max containment of eval in s, its id); -1 ids if none."""
        cands: set[int] = set()
        for t in s:
            ids = self.index.get(t)
            if ids:
                cands.update(ids)
        bj, bji, bc, bci = 0.0, -1, 0.0, -1
        for i in cands:
            e = self.sets[i]
            inter = len(s & e)
            if not inter:
                continue
            j = inter / (len(s) + len(e) - inter)
            c = inter / len(e)
            if j > bj:
                bj, bji = j, i
            if len(e) >= 4 and c > bc:
                bc, bci = c, i
        return bj, bji, bc, bci


# ------------------------------------------------------------------- eval side


class Eval:
    def __init__(self, eval_dir: Path, verify: bool):
        self.names: dict[str, str] = {}  # norm name -> original
        self.desc_exact: dict[str, str] = {}  # norm desc -> original
        desc_sets: dict[frozenset[str], str] = {}
        self.correct_desc: dict[str, str] = {}
        correct_sets: dict[frozenset[str], str] = {}
        self.correct_names: dict[str, str] = {}
        self.queries: dict[str, str] = {}
        n_records = 0
        for fname in EVAL_FILES:
            for rec in load_eval_file(eval_dir, fname, verify=verify):
                n_records += 1
                self.queries[norm_text(rec.query)] = rec.query
                anonymous = fname.startswith("random_anonymous")
                for tool in rec.tools:
                    fn = tool.get("function", {})
                    name, desc = fn.get("name", ""), fn.get("description", "")
                    is_correct = name == rec.correct_tool
                    if not anonymous and not ANON_NAME.match(name):
                        self.names[norm_name(name)] = name
                        if is_correct:
                            self.correct_names[norm_name(name)] = name
                    nd = norm_text(desc)
                    if nd:
                        self.desc_exact[nd] = desc
                        ts = toks(desc)
                        if ts:
                            desc_sets.setdefault(ts, desc)
                            if is_correct:
                                correct_sets.setdefault(ts, desc)
                        if is_correct:
                            self.correct_desc[nd] = desc
        self.n_records = n_records
        self.desc_list = list(desc_sets.values())
        self.desc_index = SetIndex(list(desc_sets))
        self.correct_list = list(correct_sets.values())
        self.correct_index = SetIndex(list(correct_sets))
        qsets = {}
        for nq, q in self.queries.items():
            ts = frozenset(nq.split())
            if ts:
                qsets.setdefault(ts, q)
        self.query_list = list(qsets.values())
        self.query_index = SetIndex(list(qsets))
        # containment: index each eval query by its first 4-word shingle
        self.qshingle: dict[str, list[str]] = defaultdict(list)
        self.short_queries: list[str] = []
        for nq in self.queries:
            words = nq.split()
            if len(words) >= 4:
                self.qshingle[" ".join(words[:4])].append(nq)
            elif nq:
                self.short_queries.append(nq)


# ------------------------------------------------------------------- scanning


REQUIRED_COLUMNS = ("context", "prompts", "responses", "uid", "source", "anonymous", "original_label")


def iter_rows(data_dir: Path):
    import pyarrow.parquet as pq

    for split in ("train", "val"):
        path = data_dir / f"{split}.parquet"
        pf = pq.ParquetFile(path)
        missing = set(REQUIRED_COLUMNS) - set(pf.schema_arrow.names)
        if missing or pf.metadata.num_rows == 0:
            raise ValueError(f"{path}: empty split or missing columns {sorted(missing)}")
        for batch in pf.iter_batches(batch_size=4096, columns=REQUIRED_COLUMNS):
            for row in batch.to_pylist():
                yield split, row


def extract_query(prompt: str) -> str:
    marker = "User request: "
    return prompt.split(marker, 1)[1] if marker in prompt else prompt


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def verify_overlap(eval_dir: Path, data_dir: Path, *, verify: bool = True) -> dict[str, Any]:
    t0 = time.time()
    ev = Eval(eval_dir, verify=verify)
    if not ev.n_records:
        raise ValueError("evaluation set is empty")
    print(f"eval: {ev.n_records} records, {len(ev.names)} named tools, "
          f"{len(ev.desc_exact)} unique descriptions, {len(ev.queries)} unique queries, "
          f"{len(ev.correct_desc)} correct-tool descriptions")

    counts: Counter[str] = Counter()
    examples: dict[str, list[dict]] = defaultdict(list)
    max_j_hist: Counter[str] = Counter()
    rows_flagged: dict[str, set] = defaultdict(set)
    tool_cache: dict[tuple[str, bool], tuple] = {}
    n_rows = Counter()
    n_tool_slots = 0

    def hit(cat: str, split: str, row: dict, **info):
        counts[cat] += 1
        rows_flagged[cat].add((split, row.get("uid")))
        if len(examples[cat]) < MAX_EXAMPLES:
            examples[cat].append({"split": split, "uid": row.get("uid"),
                                  "source": row.get("source"), **info})

    def check_tool(tool: dict, anonymous: bool) -> list[tuple[str, dict]]:
        fn = tool.get("function", {}) if isinstance(tool, dict) else {}
        name, desc = fn.get("name", ""), fn.get("description", "")
        found: list[tuple[str, dict]] = []
        nn = norm_name(name)
        if not anonymous and nn:
            if nn in ev.names:
                found.append(("name_exact_ci", {"train": name, "eval": ev.names[nn]}))
            else:
                for suf in name_suffixes(nn):
                    if suf in ev.names:
                        found.append(("name_suffix", {"train": name, "eval": ev.names[suf]}))
                        break
        nd = norm_text(desc)
        if nd and nd in ev.desc_exact:
            found.append(("desc_exact", {"train_name": name, "desc": desc[:200]}))
        ts = toks(desc)
        bj = 0.0
        if ts:
            bj, ji, bc, ci = ev.desc_index.best(ts)
            info = {"train_name": name, "train": desc[:200]}
            if bj >= 0.9:
                found.append(("desc_jaccard>=0.9", {**info, "eval": ev.desc_list[ji][:200], "sim": round(bj, 3)}))
            elif bj >= 0.8:
                found.append(("desc_jaccard>=0.8", {**info, "eval": ev.desc_list[ji][:200], "sim": round(bj, 3)}))
            if bc >= 0.9 and bj < 0.8:
                found.append(("desc_contains_eval", {**info, "eval": ev.desc_list[ci][:200], "containment": round(bc, 3)}))
        found.append(("_maxj", {"v": bj}))
        return found

    for split, row in iter_rows(data_dir):
        n_rows[split] += 1
        location = f"{split} row {n_rows[split]} ({row['uid']})"
        anonymous = row["anonymous"]
        prompts, responses = row["prompts"], row["responses"]
        if not isinstance(anonymous, bool) or not all(
            _nonempty(row[key]) for key in ("context", "uid", "source", "original_label")
        ):
            raise ValueError(f"{location}: missing or invalid metadata or catalog")
        if (not isinstance(prompts, list) or len(prompts) != 1 or not _nonempty(extract_query(prompts[0]) if isinstance(prompts[0], str) else None)
            or not isinstance(responses, list) or len(responses) != 1 or not _nonempty(responses[0])):
            raise ValueError(f"{location}: expected a nonempty prompt and answer")
        answer = responses[0]

        # queries
        nq = norm_text(extract_query(prompts[0]))
        if nq in ev.queries:
            hit("query_exact", split, row, query=nq[:200])
        else:
            words = nq.split()
            contained = None
            for k in range(len(words) - 3):
                for cand in ev.qshingle.get(" ".join(words[k:k + 4]), ()):
                    if f" {cand} " in f" {nq} ":
                        contained = cand
                        break
                if contained:
                    break
            if contained is None:
                for cand in ev.short_queries:
                    if f" {cand} " in f" {nq} ":
                        contained = cand
                        break
            if contained:
                hit("query_contains_eval", split, row, train=nq[:200], eval=contained[:200])
            qs = frozenset(words)
            if qs:
                qj, qi, _, _ = ev.query_index.best(qs)
                if qj >= 0.8:
                    hit("query_jaccard>=0.8", split, row, train=nq[:200],
                        eval=ev.query_list[qi][:200], sim=round(qj, 3))

        # tools
        answer_tool = None
        names = set()
        for line in row["context"].splitlines():
            if not line.strip():
                continue
            n_tool_slots += 1
            key = (line, anonymous)
            cached = tool_cache.get(key)
            if cached is None:
                try:
                    tool = json.loads(line)
                    fn = tool["function"]
                    if not _nonempty(fn["name"]):
                        raise ValueError("empty tool name")
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{location}: malformed tool catalog: {exc}") from exc
                cached = (fn["name"], fn.get("description", ""),
                          check_tool({"function": fn}, anonymous))
                tool_cache[key] = cached
            tname, tdesc, res = cached
            if tname in names:
                raise ValueError(f"{location}: duplicate tool name {tname}")
            names.add(tname)
            if tname == answer:
                answer_tool = (tname, tdesc)
            for cat, info in res:
                if cat == "_maxj":
                    v = info["v"]
                    max_j_hist["1.0" if v >= 1 else f"{math.floor(v * 10) / 10:.1f}"] += 1
                else:
                    hit(cat, split, row, **info)

        # answer tool vs eval correct tools
        if answer_tool is None:
            raise ValueError(f"{location}: answer {answer!r} not found in catalog")
        tname, desc = answer_tool
        real_name = row.get("original_label") or (None if anonymous else tname)
        reason = None
        if norm_name(real_name) in ev.correct_names:
            reason = f"name {real_name}"
        elif norm_text(desc) in ev.correct_desc:
            reason = "exact description"
        else:
            ts = toks(desc)
            if ts:
                bj, ji, _, _ = ev.correct_index.best(ts)
                if bj >= 0.8:
                    reason = f"jaccard {bj:.3f} vs {ev.correct_list[ji][:120]!r}"
        if reason:
            hit("answer_is_eval_correct_tool", split, row, label=real_name,
                desc=desc[:200], why=reason)

    fail_cats = ["name_exact_ci", "desc_exact", "desc_jaccard>=0.9", "query_exact",
                 "query_contains_eval", "answer_is_eval_correct_tool"]
    review_cats = ["name_suffix", "desc_jaccard>=0.8", "desc_contains_eval", "query_jaccard>=0.8"]

    print(f"\nscanned rows: {dict(n_rows)}; tool slots: {n_tool_slots}; "
          f"unique (tool, anonymous) checked: {len(tool_cache)}; {time.time() - t0:.0f}s")
    print("\nmax stemmed-token Jaccard of each tool slot vs any eval description:")
    for b in sorted(max_j_hist):
        print(f"  >= {b}: {max_j_hist[b]}")
    print("\ncategory                       tool-slot hits   rows")
    for cat in fail_cats + review_cats:
        tag = "FAIL  " if cat in fail_cats else "REVIEW"
        print(f"  {tag} {cat:30s} {counts[cat]:10d} {len(rows_flagged[cat]):8d}")
    for cat in fail_cats + review_cats:
        if examples[cat]:
            print(f"\n--- {cat} (up to {MAX_EXAMPLES}) ---")
            for ex in examples[cat]:
                print("  " + json.dumps(ex, ensure_ascii=False))

    failed = sum(counts[c] for c in fail_cats)
    print("\nRESULT:", "FAIL - evaluation overlap found" if failed
          else "PASS - no FAIL-category overlaps (inspect REVIEW examples if non-zero)")
    return {
        "scanned_rows": dict(n_rows),
        "fail": {category: counts[category] for category in fail_cats},
        "review": {category: counts[category] for category in review_cats},
        "failed": failed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--no-verify", action="store_true",
                    help="skip SHA-256 check of eval files (synthetic local tests ONLY)")
    args = ap.parse_args()
    try:
        report = verify_overlap(args.eval_dir, args.data_dir, verify=not args.no_verify)
    except (ValueError, OSError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return int(bool(report["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
