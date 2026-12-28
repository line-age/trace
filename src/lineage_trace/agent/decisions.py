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
     "uncertain": [
       {"uncertain_id": "U0001",
        "line_ids": [301],                   # through-lines left out or doubted, for a person to review
        "junction_piece_ids": [],
        "reason": "dashed red line, not in the legend, no label - for user review",
        "label": ""                          # number / name printed along it, if any
       }],
     "summary": "what was done, what is uncertain",
     "last_ids": {"P": 1, "U": 1}}           # highest number given so far per kind of id (see new_id)

Lines that are in no pipeline are not pipelines. A line belongs to at most one pipeline, and to at most one
uncertain entry; a line in a pipeline is not also uncertain (a doubtful pipeline is recorded with a low
confidence instead). `uncertain` and `last_ids` may be missing in files written before they existed.

An id is never given twice in one decision file, also not after its entry was removed: the agent still holds the
old id, and a later "replace" or "remove" with it must not hit a different entry. `last_ids` keeps the highest
number given per kind, so new ids count on from there."""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

COMMODITIES = ("oil", "gas", "products", "other", "unknown")
STATUSES = ("existing", "under_construction", "proposed", "abandoned", "unknown")
VERSION = 1


def empty() -> dict:
    return dict(version=VERSION, pipelines=[], uncertain=[], summary="", last_ids=dict(P=0, U=0))


def _number(i: str, kind: str) -> int:
    """the number of an id of the form <kind><digits> (P0012 -> 12); 0 for any other id"""
    m = re.fullmatch(kind + r"(\d+)", str(i))
    return int(m.group(1)) if m else 0


def note_id(i: str, kind: str, last: dict) -> None:
    """an id came in from outside (a file, the agent): new ids must count on from above it"""
    last[kind] = max(last.get(kind, 0), _number(i, kind))


def new_id(kind: str, taken, last: dict) -> str:
    """a fresh id of `kind` (P pipelines, U uncertain): above every id given so far, so never one used before"""
    k = max([last.get(kind, 0)] + [_number(i, kind) for i in taken]) + 1
    while f"{kind}{k:04d}" in taken:
        k += 1
    last[kind] = k
    return f"{kind}{k:04d}"


def _last_ids(decisions: dict) -> dict:
    """`last_ids` of a file, as far as it makes sense, raised to the ids the file holds"""
    raw = decisions.get("last_ids") if isinstance(decisions.get("last_ids"), dict) else {}
    last = {}
    for kind in ("P", "U"):
        try:
            last[kind] = max(0, int(raw.get(kind, 0)))
        except (TypeError, ValueError):
            last[kind] = 0
    for key, kind, field in (("pipelines", "P", "pipeline_id"), ("uncertain", "U", "uncertain_id")):
        for e in decisions.get(key) or []:
            if isinstance(e, dict):
                note_id(e.get(field) or "", kind, last)
    return last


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


def clean_uncertain(u: dict, n_lines: int, n_junction: int, where: str = "uncertain") -> tuple[dict | None, list[str]]:
    """one uncertain entry made well-formed; returns (entry or None, problems found)"""
    problems: list[str] = []
    if not isinstance(u, dict):
        return None, [f"{where}: not an object"]
    line_ids = _ids(u.get("line_ids"), n_lines, "line_id", problems, where)
    jp_ids = _ids(u.get("junction_piece_ids"), n_junction, "junction_piece_id", problems, where)
    if not line_ids and not jp_ids:
        problems.append(f"{where}: no valid line_ids - dropped")
        return None, problems
    reason = str(u.get("reason") or "").strip()
    if not reason:
        problems.append(f"{where}: no reason given - dropped")
        return None, problems
    return dict(uncertain_id=str(u.get("uncertain_id") or ""), line_ids=line_ids, junction_piece_ids=jp_ids,
                reason=reason, label=str(u.get("label") or "")), problems


def validate(decisions: dict, n_lines: int, n_junction: int) -> tuple[dict, list[str]]:
    """a decision file made well-formed, whoever wrote it. Returns (clean decisions, problems). Unknown ids are
    dropped, a line claimed twice stays with the first pipeline, pipelines left without lines are dropped."""
    problems: list[str] = []
    if not isinstance(decisions, dict) or not isinstance(decisions.get("pipelines", []), list):
        return empty(), ["decision file: not an object with a `pipelines` list"]
    last = _last_ids(decisions)
    out, used_l, used_j, seen = [], {}, {}, set()
    for k, p in enumerate(decisions.get("pipelines", [])):
        where = f"pipeline {p.get('pipeline_id') or k}" if isinstance(p, dict) else f"pipeline {k}"
        c, pr = clean_pipeline(p, n_lines, n_junction, where)
        problems += pr
        if c is None:
            continue
        if not c["pipeline_id"] or c["pipeline_id"] in seen:
            c["pipeline_id"] = new_id("P", seen, last)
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
    unc, seen_u, used_ul, used_uj = [], set(), {}, {}
    raw = decisions.get("uncertain") or []
    if not isinstance(raw, list):
        problems.append("decision file: `uncertain` is not a list - dropped")
        raw = []
    for k, u in enumerate(raw):
        where = f"uncertain {u.get('uncertain_id') or k}" if isinstance(u, dict) else f"uncertain {k}"
        c, pr = clean_uncertain(u, n_lines, n_junction, where)
        problems += pr
        if c is None:
            continue
        if not c["uncertain_id"] or c["uncertain_id"] in seen_u:
            c["uncertain_id"] = new_id("U", seen_u, last)
        for key, in_pipe, used, what in (("line_ids", used_l, used_ul, "line"),
                                         ("junction_piece_ids", used_j, used_uj, "junction piece")):
            keep = []
            for i in c[key]:
                if i in in_pipe:
                    problems.append(f"{where}: {what} {i} belongs to pipeline {in_pipe[i]} - left there")
                elif i in used:
                    problems.append(f"{where}: {what} {i} is already in {used[i]} - left there")
                else:
                    used[i] = c["uncertain_id"]
                    keep.append(i)
            c[key] = keep
        if not c["line_ids"] and not c["junction_piece_ids"]:
            problems.append(f"{where}: nothing left after removing lines claimed elsewhere - dropped")
            continue
        seen_u.add(c["uncertain_id"])
        unc.append(c)
    return dict(version=VERSION, pipelines=out, uncertain=unc, summary=str(decisions.get("summary") or ""),
                last_ids=last), problems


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

    def uncertain_owner(self) -> dict[int, str]:
        return {i: u["uncertain_id"] for u in self.data["uncertain"] for i in u["line_ids"]}

    def _release(self, key: str, ids: list[int], pid: str, what: str) -> list[str]:
        """lines just recorded in pipeline `pid` leave the uncertain entries they were in (caller holds the lock)"""
        notes, keep = [], []
        for u in self.data["uncertain"]:
            moved = [i for i in u[key] if i in ids]
            if moved:
                u[key] = [i for i in u[key] if i not in moved]
                notes.append(f"{what} {', '.join(map(str, moved))} moved from {u['uncertain_id']} to {pid}"
                             + ("" if u["line_ids"] or u["junction_piece_ids"] else f"; {u['uncertain_id']} is empty and removed"))
            if u["line_ids"] or u["junction_piece_ids"]:
                keep.append(u)
        self.data["uncertain"] = keep
        return notes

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
                for key, what in (("line_ids", "line"), ("junction_piece_ids", "junction piece")):
                    taken = {i: q["pipeline_id"] for q in by_id.values() if q["pipeline_id"] != c["pipeline_id"] for i in q[key]}
                    clash = [i for i in c[key] if i in taken]
                    for i in clash:
                        problems.append(f"{where}: {what} {i} already belongs to {taken[i]} - not added; remove it there first")
                    c[key] = [i for i in c[key] if i not in taken]
                if not c["line_ids"] and not c["junction_piece_ids"]:
                    problems.append(f"{where}: nothing left to add")
                    continue
                if not c["pipeline_id"]:                  # a new id only for an entry that is recorded
                    c["pipeline_id"] = new_id("P", by_id, self.data["last_ids"])
                else:
                    note_id(c["pipeline_id"], "P", self.data["last_ids"])
                by_id[c["pipeline_id"]] = c
                ids.append(c["pipeline_id"])
                problems += self._release("line_ids", c["line_ids"], c["pipeline_id"], "line")
                problems += self._release("junction_piece_ids", c["junction_piece_ids"], c["pipeline_id"], "junction piece")
            self.data["pipelines"] = list(by_id.values())
            self._save()
        return ids, problems

    def set_uncertain(self, entries: list[dict]) -> tuple[list[str], list[str]]:
        """add uncertain entries, or replace those whose uncertain_id exists. A line that is in a pipeline is not
        added (a doubtful pipeline keeps a low confidence instead). Returns (ids written, problems)."""
        ids, problems = [], []
        with self._lock:
            by_id = {u["uncertain_id"]: u for u in self.data["uncertain"]}
            for k, u in enumerate(entries):
                where = f"uncertain {u.get('uncertain_id') or k}" if isinstance(u, dict) else f"uncertain {k}"
                c, pr = clean_uncertain(u, self.n_lines, self.n_junction, where)
                problems += pr
                if c is None:
                    continue
                for key, what in (("line_ids", "line"), ("junction_piece_ids", "junction piece")):
                    in_pipe = {i: q["pipeline_id"] for q in self.data["pipelines"] for i in q[key]}
                    taken = {i: q["uncertain_id"] for q in by_id.values() if q["uncertain_id"] != c["uncertain_id"] for i in q[key]}
                    for i in c[key]:
                        if i in in_pipe:
                            problems.append(f"{where}: {what} {i} belongs to pipeline {in_pipe[i]} - not added; a doubtful "
                                            "pipeline keeps a low confidence, or remove it from the pipeline first")
                        elif i in taken:
                            problems.append(f"{where}: {what} {i} is already in {taken[i]} - not added")
                    c[key] = [i for i in c[key] if i not in in_pipe and i not in taken]
                if not c["line_ids"] and not c["junction_piece_ids"]:
                    problems.append(f"{where}: nothing left to add")
                    continue
                if not c["uncertain_id"]:                 # a new id only for an entry that is recorded
                    c["uncertain_id"] = new_id("U", by_id, self.data["last_ids"])
                else:
                    note_id(c["uncertain_id"], "U", self.data["last_ids"])
                by_id[c["uncertain_id"]] = c
                ids.append(c["uncertain_id"])
            self.data["uncertain"] = list(by_id.values())
            self._save()
        return ids, problems

    def remove_uncertain(self, uncertain_ids: list[str]) -> list[str]:
        with self._lock:
            gone = [u["uncertain_id"] for u in self.data["uncertain"] if u["uncertain_id"] in set(uncertain_ids)]
            self.data["uncertain"] = [u for u in self.data["uncertain"] if u["uncertain_id"] not in set(uncertain_ids)]
            self._save()
        return gone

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
