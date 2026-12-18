"""The decision file: what the agent decided, and nothing else.

    {"version": 1,
     "pipelines": [
       {"pipeline_id": "P0001",
        "line_ids": [12, 87, 90],            # through-lines that together are this pipeline (joined in the result)
        "junction_piece_ids": [],            # junction pieces that belong to it (optional)
        "commodity": "gas",                  # oil | gas | products | other | unknown
        "status": "existing",                # existing | under_construction | proposed | abandoned | unknown
        "operator": "Texas Eastern Transmission Corp.",   # company, if the map tells
        "label": "97",                       # number / name printed along the line, as on the map
        "confidence": 0.8,                   # 0..1
        "evidence": "red solid line, numbered 97 near Monroe; index entry 97",
        "attributes": {"diameter_in": 24}    # anything else the task prompt asks for
       }],
     "summary": "what was done, what is uncertain"}

Lines that are in no pipeline are not pipelines. A line belongs to at most one pipeline."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

COMMODITIES = ("oil", "gas", "products", "other", "unknown")
STATUSES = ("existing", "under_construction", "proposed", "abandoned", "unknown")
VERSION = 1


def empty() -> dict:
    return dict(version=VERSION, pipelines=[], summary="")


def _ids(value, n: int, what: str, problems: list[str], where: str) -> list[int]:
    out = []
    for v in value or []:
        try:
            i = int(v)
        except (TypeError, ValueError):
            problems.append(f"{where}: {what} {v!r} is not a number")
            continue
        if not 0 <= i < n:
            problems.append(f"{where}: {what} {i} does not exist (valid: 0..{n - 1})")
        elif i not in out:
            out.append(i)
    return out


def clean_pipeline(p: dict, n_lines: int, n_junction: int, where: str = "pipeline") -> tuple[dict | None, list[str]]:
    """one pipeline entry made well-formed; returns (entry or None, problems found)"""
    problems: list[str] = []
    if not isinstance(p, dict):
        return None, [f"{where}: not an object"]
    line_ids = _ids(p.get("line_ids"), n_lines, "line_id", problems, where)
    jp_ids = _ids(p.get("junction_piece_ids"), n_junction, "junction_piece_id", problems, where)
    if not line_ids and not jp_ids:
        problems.append(f"{where}: no valid line_ids - dropped")
        return None, problems
    commodity = str(p.get("commodity") or "unknown").lower()
    if commodity not in COMMODITIES:
        problems.append(f"{where}: commodity {commodity!r} is not one of {', '.join(COMMODITIES)} - set to other")
        commodity = "other"
    status = str(p.get("status") or "unknown").lower()
    if status not in STATUSES:
        problems.append(f"{where}: status {status!r} is not one of {', '.join(STATUSES)} - set to unknown")
        status = "unknown"
    try:
        conf = min(1.0, max(0.0, float(p.get("confidence", 0.5))))
    except (TypeError, ValueError):
        problems.append(f"{where}: confidence {p.get('confidence')!r} is not a number - set to 0.5")
        conf = 0.5
    attrs = p.get("attributes") or {}
    if not isinstance(attrs, dict):
        problems.append(f"{where}: attributes is not an object - dropped")
        attrs = {}
    return dict(pipeline_id=str(p.get("pipeline_id") or ""), line_ids=line_ids, junction_piece_ids=jp_ids,
                commodity=commodity, status=status, operator=str(p.get("operator") or ""), label=str(p.get("label") or ""),
                confidence=round(conf, 3), evidence=str(p.get("evidence") or ""), attributes=attrs), problems


def validate(decisions: dict, n_lines: int, n_junction: int) -> tuple[dict, list[str]]:
    """a decision file made well-formed, whoever wrote it. Returns (clean decisions, problems). Unknown ids are
    dropped, a line claimed twice stays with the first pipeline, pipelines left without lines are dropped."""
    problems: list[str] = []
    if not isinstance(decisions, dict) or not isinstance(decisions.get("pipelines", []), list):
        return empty(), ["decision file: not an object with a `pipelines` list"]
    out, used_l, used_j, seen = [], {}, {}, set()
    for k, p in enumerate(decisions.get("pipelines", [])):
        where = f"pipeline {p.get('pipeline_id') or k}" if isinstance(p, dict) else f"pipeline {k}"
        c, pr = clean_pipeline(p, n_lines, n_junction, where)
        problems += pr
        if c is None:
            continue
        if not c["pipeline_id"] or c["pipeline_id"] in seen:
            c["pipeline_id"] = next_id(seen)
        for key, used, what in (("line_ids", used_l, "line"), ("junction_piece_ids", used_j, "junction piece")):
            keep = []
            for i in c[key]:
                if i in used:
                    problems.append(f"{where}: {what} {i} already belongs to {used[i]} - left there")
                else:
                    used[i] = c["pipeline_id"]
                    keep.append(i)
            c[key] = keep
        if not c["line_ids"] and not c["junction_piece_ids"]:
            problems.append(f"{where}: nothing left after removing lines claimed twice - dropped")
            continue
        seen.add(c["pipeline_id"])
        out.append(c)
    return dict(version=VERSION, pipelines=out, summary=str(decisions.get("summary") or "")), problems


def next_id(taken) -> str:
    k = len(taken) + 1
    while f"P{k:04d}" in taken:
        k += 1
    return f"P{k:04d}"


class DecisionStore:
    """decisions.json with every change written at once, so a run that stops keeps what was decided so far"""

    def __init__(self, path: str | Path, n_lines: int, n_junction: int):
        self.path, self.n_lines, self.n_junction = Path(path), n_lines, n_junction
        self._lock = threading.Lock()
        self.finished = False
        if self.path.exists():
            self.data, _ = validate(json.loads(self.path.read_text()), n_lines, n_junction)
        else:
            self.data = empty()
            self._save()

    def _save(self) -> None:
        tmp = self.path.with_suffix(".json.part")
        tmp.write_text(json.dumps(self.data, indent=1))
        os.replace(tmp, self.path)

    def owner(self) -> dict[int, str]:
        return {i: p["pipeline_id"] for p in self.data["pipelines"] for i in p["line_ids"]}

    def set(self, pipelines: list[dict]) -> tuple[list[str], list[str]]:
        """add pipelines, or replace those whose pipeline_id exists. Returns (ids written, problems)."""
        ids, problems = [], []
        with self._lock:
            by_id = {p["pipeline_id"]: p for p in self.data["pipelines"]}
            for k, p in enumerate(pipelines):
                where = f"pipeline {p.get('pipeline_id') or k}" if isinstance(p, dict) else f"pipeline {k}"
                c, pr = clean_pipeline(p, self.n_lines, self.n_junction, where)
                problems += pr
                if c is None:
                    continue
                if not c["pipeline_id"]:
                    c["pipeline_id"] = next_id(by_id)
                for key, what in (("line_ids", "line"), ("junction_piece_ids", "junction piece")):
                    taken = {i: q["pipeline_id"] for q in by_id.values() if q["pipeline_id"] != c["pipeline_id"] for i in q[key]}
                    clash = [i for i in c[key] if i in taken]
                    for i in clash:
                        problems.append(f"{where}: {what} {i} already belongs to {taken[i]} - not added; remove it there first")
                    c[key] = [i for i in c[key] if i not in taken]
                if not c["line_ids"] and not c["junction_piece_ids"]:
                    problems.append(f"{where}: nothing left to add")
                    continue
                by_id[c["pipeline_id"]] = c
                ids.append(c["pipeline_id"])
            self.data["pipelines"] = list(by_id.values())
            self._save()
        return ids, problems

    def remove(self, pipeline_ids: list[str]) -> list[str]:
        with self._lock:
            gone = [p["pipeline_id"] for p in self.data["pipelines"] if p["pipeline_id"] in set(pipeline_ids)]
            self.data["pipelines"] = [p for p in self.data["pipelines"] if p["pipeline_id"] not in set(pipeline_ids)]
            self._save()
        return gone

    def finish(self, summary: str) -> None:
        with self._lock:
            self.data["summary"] = str(summary or "")
            self.finished = True
            self._save()
