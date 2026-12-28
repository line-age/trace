"""What the agent can do. `ToolBox` holds plain Python methods (so they can be tested and used without any SDK);
`sdk_server` wraps them as tools of an in-process MCP server for the Claude Agent SDK.

Looking:    view_map
Querying:   find_lines, line_details, find_text
Deciding:   set_pipelines, remove_pipelines, set_uncertain, remove_uncertain, list_pipelines, finish
All coordinates are pixels of the input image (x right, y down)."""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, box

from ..raster import load_map
from .decisions import COMMODITIES, STATUSES, DecisionStore

PALETTE = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (0, 160, 160), (240, 50, 230),
           (128, 128, 0), (170, 110, 40), (0, 0, 128), (128, 0, 0), (0, 128, 128)]
OVERLAYS = ("lines", "pipelines", "support", "text", "none")
REF_COLOURS = {"states": (200, 0, 200), "counties": (0, 150, 210)}      # magenta, blue


class ToolBox:
    def __init__(self, workspace: str | Path, image_path: str, lines_json: str, text_json: str, view_max_px: int = 1400):
        self.ws = Path(workspace)
        self.image_path = image_path
        data = json.loads(Path(lines_json).read_text())
        self.lines, self.junction = data["lines"], data["junction_pieces"]
        self.text = json.loads(Path(text_json).read_text())
        self.geoms = [LineString(l["xy"]) for l in self.lines]
        self.jgeoms = [LineString(l["xy"]) for l in self.junction]
        self.tree = shapely.STRtree(self.geoms) if self.geoms else None
        self.jtree = shapely.STRtree(self.jgeoms) if self.jgeoms else None
        self.tpts = np.array([[t["x"], t["y"]] for t in self.text], np.float32).reshape(-1, 2)
        self.store = DecisionStore(self.ws / "decisions.json", len(self.lines), len(self.junction))
        self.view_max_px = view_max_px
        self.n_views = 0
        rf = self.ws / "reference_lines.json"          # the run's state / county lines in pixels (extract_lines)
        self.refs = json.loads(rf.read_text()) if rf.exists() else {}
        # what a run without reference files has is what it had before them: no `support` overlay, no county column
        self.overlays = OVERLAYS if self.refs else tuple(o for o in OVERLAYS if o != "support")
        self.has_county = bool(self.lines) and "on_county_line" in self.lines[0]

    # ------------------------------------------------------------------ helpers
    @property
    def size(self) -> tuple[int, int]:
        h, w = load_map(self.image_path).shape
        return w, h

    def _region(self, x0=None, y0=None, x1=None, y1=None) -> tuple[int, int, int, int]:
        w, h = self.size
        x0, y0 = (0 if x0 is None else x0), (0 if y0 is None else y0)
        x1, y1 = (w if x1 is None else x1), (h if y1 is None else y1)
        x0, x1 = sorted((int(round(x0)), int(round(x1))))
        y0, y1 = sorted((int(round(y0)), int(round(y1))))
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            raise ValueError(f"empty region; the image is {w} x {h} px")
        return x0, y0, x1, y1

    def _in(self, tree, x0, y0, x1, y1) -> list[int]:
        if tree is None:
            return []
        return sorted(int(i) for i in tree.query(box(x0, y0, x1, y1), predicate="intersects"))

    @staticmethod
    def _label(img, text, x, y, colour):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        x = int(min(max(x - tw // 2, 1), img.shape[1] - tw - 2))
        y = int(min(max(y + th // 2, th + 2), img.shape[0] - 3))
        cv2.rectangle(img, (x - 2, y - th - 2), (x + tw + 2, y + 3), (255, 255, 255), -1)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------ looking
    def view_map(self, x0=None, y0=None, x1=None, y1=None, overlay: str = "lines", max_labels: int = 70) -> tuple[bytes, str]:
        """picture of a region of the map (JPEG bytes) and a caption that says what is drawn"""
        if overlay not in self.overlays:
            raise ValueError(f"overlay must be one of {', '.join(self.overlays)}")
        x0, y0, x1, y1 = self._region(x0, y0, x1, y1)
        m = load_map(self.image_path)
        s = min(3.0, self.view_max_px / max(x1 - x0, y1 - y0))
        crop = np.ascontiguousarray(m.rgb[y0:y1, x0:x1])
        img = cv2.resize(crop, (max(2, int((x1 - x0) * s)), max(2, int((y1 - y0) * s))),
                         interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        notes = [f"region x {x0}-{x1}, y {y0}-{y1} px, shown at {s:.2f} x (1 picture px = {1 / s:.1f} map px)"]
        region = box(x0, y0, x1, y1)

        def pts(g):
            return ((np.asarray(g.coords) - [x0, y0]) * s).astype(np.int32)

        def anchor(g):
            part = g.intersection(region)
            if part.is_empty:
                return None
            if part.geom_type != "LineString":
                parts = [p for p in getattr(part, "geoms", []) if p.geom_type == "LineString"]
                if not parts:
                    return None
                part = max(parts, key=lambda p: p.length)
            p = part.interpolate(0.5, normalized=True)
            return (p.x - x0) * s, (p.y - y0) * s

        if overlay in ("lines", "pipelines"):
            img = (img.astype(np.float32) * 0.6 + 255 * 0.4).astype(np.uint8)
            ids = self._in(self.tree, x0, y0, x1, y1)
            owner = self.store.owner()
            for j in self._in(self.jtree, x0, y0, x1, y1):
                cv2.polylines(img, [pts(self.jgeoms[j])], False, (150, 150, 150), 1, cv2.LINE_AA)
            if overlay == "lines":
                show = sorted(ids, key=lambda i: -self.geoms[i].intersection(region).length)[:max_labels]
                for i in ids:
                    cv2.polylines(img, [pts(self.geoms[i])], False, PALETTE[i % len(PALETTE)], 2, cv2.LINE_AA)
                for i in show:
                    a = anchor(self.geoms[i])
                    if a:
                        self._label(img, str(i), a[0], a[1], PALETTE[i % len(PALETTE)])
                notes.append(f"{len(ids)} through-lines, each in its own colour with its line_id"
                             + (f" (ids shown for the {len(show)} longest; zoom in for the rest)" if len(show) < len(ids) else "")
                             + "; junction pieces thin grey")
            else:
                chosen, doubted = {}, {}
                unc = self.store.uncertain_owner()
                for i in ids:
                    if i in owner:
                        cv2.polylines(img, [pts(self.geoms[i])], False, (215, 20, 30), 3, cv2.LINE_AA)
                        chosen.setdefault(owner[i], i)
                    elif i in unc:
                        cv2.polylines(img, [pts(self.geoms[i])], False, (240, 140, 0), 2, cv2.LINE_AA)
                        doubted.setdefault(unc[i], i)
                    else:
                        cv2.polylines(img, [pts(self.geoms[i])], False, (90, 110, 160), 1, cv2.LINE_AA)
                for pid, i in list(chosen.items())[:max_labels]:
                    a = anchor(self.geoms[i])
                    if a:
                        self._label(img, pid, a[0], a[1], (160, 0, 0))
                for uid, i in list(doubted.items())[:max_labels]:
                    a = anchor(self.geoms[i])
                    if a:
                        self._label(img, uid, a[0], a[1], (170, 90, 0))
                notes.append(f"lines recorded as pipelines thick red with their pipeline_id ({len(chosen)} pipelines here), "
                             f"uncertain lines orange with their uncertain_id ({len(doubted)} here), other lines thin blue-grey")
        elif overlay == "support":
            img = (img.astype(np.float32) * 0.6 + 255 * 0.4).astype(np.uint8)
            owner = self.store.owner()
            for i in self._in(self.tree, x0, y0, x1, y1):
                if i in owner:
                    cv2.polylines(img, [pts(self.geoms[i])], False, (215, 20, 30), 3, cv2.LINE_AA)
            said = []
            for name, r in self.refs.items():
                n = 0
                for xy in r["lines"]:
                    g = LineString(xy)
                    if g.intersects(region):
                        cv2.polylines(img, [pts(g)], False, REF_COLOURS.get(name, (0, 0, 0)), 2, cv2.LINE_AA)
                        n += 1
                colour = {"states": "magenta", "counties": "blue"}.get(name, "black")
                said.append(f"{name} {colour} ({n} lines here; {'shifted onto the print' if r.get('shifted') else 'not shifted'})")
            notes.append(("reference lines: " + ", ".join(said) if said else "no state or county file was given for this run")
                         + "; recorded pipelines thick red")
        elif overlay == "text":
            hit = [t for t in self.text if x0 <= t["x"] < x1 and y0 <= t["y"] < y1]
            for t in hit:
                q = ((np.asarray(t["quad"]) - [x0, y0]) * s).astype(np.int32)
                cv2.polylines(img, [q], True, (0, 90, 220), 1, cv2.LINE_AA)
                self._label(img, f"{t['text_id']}:{t['text']}"[:24], q[:, 0].mean(), q[:, 1].min() - 8, (0, 60, 170))
            notes.append(f"{len(hit)} labels boxed, each with text_id:text")
        else:
            notes.append("the map as scanned, nothing drawn on it")
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        self.n_views += 1
        return buf.tobytes(), "; ".join(notes)

    # ------------------------------------------------------------------ querying
    def find_lines(self, x0=None, y0=None, x1=None, y1=None, near_x=None, near_y=None, radius_px=None, min_length_px=0,
                   max_length_px=None, color_name=None, ink_id=None, min_face_share=None, on_state_border=None,
                   on_county_line=None, in_pipeline=None, sort="length", limit=100) -> str:
        """table of through-lines that match"""
        if near_x is not None and near_y is not None:
            r = float(radius_px or 80)
            pt = shapely.Point(float(near_x), float(near_y))
            ids = self._in(self.tree, near_x - r, near_y - r, near_x + r, near_y + r)
            dist = {i: self.geoms[i].distance(pt) for i in ids}
            ids = [i for i in ids if dist[i] <= r]
        else:
            ids, dist = self._in(self.tree, *self._region(x0, y0, x1, y1)), None
        owner, unc = self.store.owner(), self.store.uncertain_owner()
        names = {c.strip().lower() for c in color_name.split(",")} if color_name else None
        inks = {int(v) for v in str(ink_id).split(",") if v.strip()} if ink_id not in (None, "") else None
        rows = []
        for i in ids:
            l = self.lines[i]
            if l["length_px"] < (min_length_px or 0) or (max_length_px and l["length_px"] > max_length_px):
                continue
            if names and l["color_name"] not in names:
                continue
            if inks is not None and l.get("ink_id", 0) not in inks:
                continue
            if min_face_share is not None and (l.get("face_share") is None or l["face_share"] < float(min_face_share)):
                continue
            if on_state_border is not None and bool(l["on_state_border"]) != bool(on_state_border):
                continue
            if on_county_line is not None and bool(l.get("on_county_line")) != bool(on_county_line):
                continue
            if in_pipeline is not None and (i in owner) != bool(in_pipeline):
                continue
            rows.append(i)
        if dist is not None and sort == "distance":
            rows.sort(key=lambda i: dist[i])
        elif sort == "id":
            rows.sort()
        else:
            rows.sort(key=lambda i: -self.lines[i]["length_px"])
        total, rows = len(rows), rows[:max(1, int(limit))]
        out = ["line_id,length_px,length_km,color,color_name,ink_id,ink_share,face_share,on_state_border,"
               + ("on_county_line," if self.has_county else "") + "n_junctions,"
               "n_bends,parallel_run,max_join_px,"
               "x_start,y_start,x_end,y_end,pipeline_id,uncertain_id" + (",distance_px" if dist is not None else "")]
        for i in rows:
            l, xy = self.lines[i], self.lines[i]["xy"]
            out.append(",".join(str(v) for v in [
                i, l["length_px"], l["length_km"], l["color"], l["color_name"], l.get("ink_id", 0), _v(l.get("ink_share")),
                _v(l.get("face_share")), int(l["on_state_border"])] + ([int(bool(l["on_county_line"]))] if self.has_county else []) + [
                l["n_junctions"],
                l["n_bends"], int(l["parallel_run"]), l["max_join_px"], round(xy[0][0]), round(xy[0][1]), round(xy[-1][0]),
                round(xy[-1][1]), owner.get(i, ""), unc.get(i, "")] + ([round(dist[i], 1)] if dist is not None else [])))
        head = f"{total} lines match" + (f", the first {len(rows)} shown (sort={sort})" if total > len(rows) else "")
        return head + "\n" + "\n".join(out)

    def line_details(self, line_ids: list[int], end_radius_px: float = 25, text_radius_px: float = 60) -> str:
        """per line: attributes, path, the lines that touch its two ends, and the labels next to it"""
        owner, unc = self.store.owner(), self.store.uncertain_owner()
        out = []
        for i in [int(v) for v in line_ids][:25]:
            if not 0 <= i < len(self.lines):
                out.append(f"line {i}: does not exist (valid: 0..{len(self.lines) - 1})")
                continue
            l, g = self.lines[i], self.geoms[i]
            xy = np.asarray(l["xy"])
            step = max(1, len(xy) // 12)
            sample = xy[::step] if (len(xy) - 1) % step == 0 else np.vstack([xy[::step], xy[-1:]])
            path = " ".join(f"({round(x)},{round(y)})" for x, y in sample)
            out.append(f"line {i}: {l['length_px']} px = {l['length_km']} km, colour {l['color']} ({l['color_name']}), "
                       f"ink_id={l.get('ink_id', 0)} (ink_share={_v(l.get('ink_share'))}), face_share={_v(l.get('face_share'))}, "
                       f"on_state_border={bool(l['on_state_border'])}, "
                       + (f"on_county_line={bool(l['on_county_line'])}, " if self.has_county else "")
                       + f"n_pieces={l['n_pieces']}, n_junctions={l['n_junctions']}, "
                       f"n_bends={l['n_bends']}, parallel_run={bool(l['parallel_run'])}, max_join_px={l['max_join_px']}, "
                       f"pipeline={owner.get(i, '-')}, uncertain={unc.get(i, '-')}\n  path: {path}")
            for name, p in (("start", xy[0]), ("end", xy[-1])):
                near = []
                for j in self._in(self.tree, p[0] - end_radius_px, p[1] - end_radius_px, p[0] + end_radius_px, p[1] + end_radius_px):
                    d = self.geoms[j].distance(shapely.Point(*p))
                    if j != i and d <= end_radius_px:
                        near.append((d, j))
                near.sort()
                out.append(f"  at its {name} ({round(p[0])},{round(p[1])}): " + (", ".join(
                    f"line {j} ({self.lines[j]['color_name']}, {self.lines[j]['length_px']} px, {d:.0f} px away)"
                    for d, j in near[:8]) or "no other line"))
            if len(self.tpts):
                d = shapely.distance(g, shapely.points(self.tpts))
                idx = [int(k) for k in np.argsort(d)[:12] if d[k] <= text_radius_px]
                out.append("  labels next to it: " + (", ".join(
                    f"{self.text[k]['text']!r} ({self.text[k]['kind']}, text_id {self.text[k]['text_id']}, {d[k]:.0f} px)"
                    for k in idx) or "none"))
        return "\n".join(out)

    def find_text(self, query=None, kind=None, x0=None, y0=None, x1=None, y1=None, limit=100) -> str:
        """table of labels: by text (regular expression, case-insensitive), kind and / or region"""
        x0, y0, x1, y1 = self._region(x0, y0, x1, y1)
        rx = re.compile(query, re.I) if query else None
        kinds = {k.strip().lower() for k in kind.split(",")} if kind else None
        rows = [t for t in self.text if x0 <= t["x"] < x1 and y0 <= t["y"] < y1 and (not kinds or t["kind"] in kinds)
                and (not rx or rx.search(t["text"]) or rx.search(t.get("ocr_text") or ""))]
        total, rows = len(rows), rows[:max(1, int(limit))]
        out = [f"{total} labels match" + (f", the first {len(rows)} shown" if total > len(rows) else ""),
               "text_id,text,kind,conf,x,y,angle_deg,height_px,lon,lat"]
        for t in rows:
            out.append(",".join(str(v) for v in [t["text_id"], json.dumps(t["text"]), t["kind"], t["conf"], round(t["x"]),
                                                 round(t["y"]), t["angle_deg"], t["height_px"], round(t["lon"], 5), round(t["lat"], 5)]))
        return "\n".join(out)

    # ------------------------------------------------------------------ deciding
    def set_pipelines(self, pipelines: list[dict]) -> str:
        ids, problems = self.store.set(pipelines)
        msg = f"recorded {len(ids)} pipeline(s): {', '.join(ids) or '-'}; {len(self.store.data['pipelines'])} in total"
        return msg + ("\nproblems:\n- " + "\n- ".join(problems) if problems else "")

    def remove_pipelines(self, pipeline_ids: list[str]) -> str:
        gone = self.store.remove([str(p) for p in pipeline_ids])
        return f"removed {len(gone)}: {', '.join(gone) or '-'}; {len(self.store.data['pipelines'])} left"

    def set_uncertain(self, entries: list[dict]) -> str:
        ids, problems = self.store.set_uncertain(entries)
        msg = f"recorded {len(ids)} uncertain entr{'y' if len(ids) == 1 else 'ies'}: {', '.join(ids) or '-'}; " \
              f"{len(self.store.data['uncertain'])} in total"
        return msg + ("\nproblems:\n- " + "\n- ".join(problems) if problems else "")

    def remove_uncertain(self, uncertain_ids: list[str]) -> str:
        gone = self.store.remove_uncertain([str(u) for u in uncertain_ids])
        return f"removed {len(gone)}: {', '.join(gone) or '-'}; {len(self.store.data['uncertain'])} left"

    def list_pipelines(self) -> str:
        ps = self.store.data["pipelines"]
        out = [f"{len(ps)} pipelines recorded", "pipeline_id,commodity,status,operator,label,confidence,n_lines,length_km,line_ids"]
        for p in ps:
            km = sum(self.lines[i]["length_km"] for i in p["line_ids"])
            ids = " ".join(str(i) for i in p["line_ids"][:30]) + (" ..." if len(p["line_ids"]) > 30 else "")
            out.append(",".join(str(v) for v in [p["pipeline_id"], p["commodity"], p["status"], json.dumps(p["operator"]),
                                                 json.dumps(p["label"]), p["confidence"], len(p["line_ids"]), round(km, 1), ids]))
        us = self.store.data["uncertain"]
        out += ["", f"{len(us)} uncertain entries recorded", "uncertain_id,label,n_lines,length_km,line_ids,reason"]
        for u in us:
            km = sum(self.lines[i]["length_km"] for i in u["line_ids"])
            ids = " ".join(str(i) for i in u["line_ids"][:30]) + (" ..." if len(u["line_ids"]) > 30 else "")
            out.append(",".join(str(v) for v in [u["uncertain_id"], json.dumps(u["label"]), len(u["line_ids"]), round(km, 1),
                                                 ids, json.dumps(u["reason"])]))
        return "\n".join(out)

    def finish(self, summary: str) -> str:
        self.store.finish(summary)
        return (f"finished with {len(self.store.data['pipelines'])} pipelines and {len(self.store.data['uncertain'])} "
                "uncertain entries. Nothing more to do.")


def _v(x):
    """a value for a table cell: empty when unknown"""
    return "" if x is None or (isinstance(x, float) and x != x) else x


# ---------------------------------------------------------------------- Claude Agent SDK wrapping
_NUM = {"type": "number"}
_REGION = {"x0": _NUM, "y0": _NUM, "x1": _NUM, "y1": _NUM}
_PIPELINE = {
    "type": "object",
    "properties": {
        "pipeline_id": {"type": "string", "description": "leave out for a new pipeline; give an existing id to replace it"},
        "line_ids": {"type": "array", "items": {"type": "integer"},
                     "description": "through-lines that together are this one pipeline; they are joined in the result"},
        "junction_piece_ids": {"type": "array", "items": {"type": "integer"}},
        "commodity": {"type": "string", "enum": list(COMMODITIES)},
        "status": {"type": "string", "enum": list(STATUSES)},
        "operator": {"type": "string"},
        "label": {"type": "string", "description": "number or name printed along the line, as on the map"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "evidence": {"type": "string", "description": "what on the map makes this a pipeline of that kind"},
        "attributes": {"type": "object", "description": "any further fields the task asks for"},
    },
    "required": ["line_ids"],
}
_UNCERTAIN = {
    "type": "object",
    "properties": {
        "uncertain_id": {"type": "string", "description": "leave out for a new entry; give an existing id to replace it"},
        "line_ids": {"type": "array", "items": {"type": "integer"},
                     "description": "through-lines this entry is about (none of them in a recorded pipeline)"},
        "junction_piece_ids": {"type": "array", "items": {"type": "integer"}},
        "reason": {"type": "string", "description": "why it was left out or is doubtful, and what it may be"},
        "label": {"type": "string", "description": "number or name printed along it, as on the map, if any"},
    },
    "required": ["line_ids", "reason"],
}
TOOL_NAMES = ["view_map", "find_lines", "line_details", "find_text", "set_pipelines", "remove_pipelines", "set_uncertain",
              "remove_uncertain", "list_pipelines", "finish"]


def sdk_server(tb: ToolBox, name: str = "trace"):
    """the tool box as an in-process MCP server for claude-agent-sdk; tools are called mcp__<name>__<tool>"""
    from claude_agent_sdk import create_sdk_mcp_server, tool

    def text(s: str) -> dict:
        return {"content": [{"type": "text", "text": s}]}

    def guarded(fn):
        async def call(args):
            try:
                return fn(args or {})
            except Exception as e:                # the agent gets the reason and can correct itself
                return {"content": [{"type": "text", "text": f"error: {type(e).__name__}: {e}"}], "is_error": True}
        return call

    def _view(a):
        jpg, caption = tb.view_map(a.get("x0"), a.get("y0"), a.get("x1"), a.get("y1"), a.get("overlay", "lines"))
        return {"content": [{"type": "text", "text": caption},
                            {"type": "image", "data": base64.b64encode(jpg).decode(), "mimeType": "image/jpeg"}]}

    w, h = tb.size
    tools = [
        tool("view_map", f"Look at a region of the map (the image is {w} x {h} px). overlay: 'lines' = every through-line "
             "in its own colour with its line_id; 'pipelines' = what you have recorded so far in red; "
             + ("'support' = the run's state and county lines (shifted onto the print where they were matched) with your "
                "pipelines in red; " if tb.refs else "")
             + "'text' = the labels that were read, boxed; 'none' = the scan itself. Leave the region out for the whole sheet. A small region is "
             "shown enlarged: zoom in to read ids, line styles and lettering.",
             {"type": "object", "properties": {**_REGION, "overlay": {"type": "string", "enum": list(tb.overlays)}}})(guarded(_view)),
        tool("find_lines", "Table of through-lines: inside a region (x0, y0, x1, y1), or within radius_px of a point "
             "(near_x, near_y). Filters: min_length_px, max_length_px, color_name (comma-separated: black, grey, pale, red, "
             "orange, brown, yellow, green, blue, purple), ink_id (comma-separated ids of the inks in sheet.json), "
             "min_face_share (0-1: share of the line inside the map face), on_state_border, "
             + ("on_county_line, " if tb.has_county else "") + "in_pipeline. "
             "sort: length | distance | id.",
             {"type": "object", "properties": {**_REGION, "near_x": _NUM, "near_y": _NUM, "radius_px": _NUM,
                                               "min_length_px": _NUM, "max_length_px": _NUM, "color_name": {"type": "string"},
                                               "ink_id": {"type": "string"}, "min_face_share": _NUM,
                                               "on_state_border": {"type": "boolean"},
                                               **({"on_county_line": {"type": "boolean"}} if tb.has_county else {}),
                                               "in_pipeline": {"type": "boolean"},
                                               "sort": {"type": "string", "enum": ["length", "distance", "id"]},
                                               "limit": {"type": "integer"}}})(guarded(lambda a: text(tb.find_lines(**a)))),
        tool("line_details", "For up to 25 lines: attributes, path, which lines touch each of its two ends (candidates to "
             "join), and the labels next to it.",
             {"type": "object", "properties": {"line_ids": {"type": "array", "items": {"type": "integer"}}},
              "required": ["line_ids"]})(guarded(lambda a: text(tb.line_details(a["line_ids"])))),
        tool("find_text", "Table of the labels read on the map: by text (regular expression, case-insensitive), kind "
             "(number, place, county, state, known, word, other; comma-separated) and / or region.",
             {"type": "object", "properties": {"query": {"type": "string"}, "kind": {"type": "string"}, **_REGION,
                                               "limit": {"type": "integer"}}})(guarded(lambda a: text(tb.find_text(**a)))),
        tool("set_pipelines", "Record pipelines. Each entry is ONE pipeline made of one or more through-lines (line_ids); "
             "the lines of an entry are joined into one feature. Give pipeline_id to replace an entry you recorded before. "
             "A line can belong to one pipeline only.",
             {"type": "object", "properties": {"pipelines": {"type": "array", "items": _PIPELINE}},
              "required": ["pipelines"]})(guarded(lambda a: text(tb.set_pipelines(a["pipelines"])))),
        tool("remove_pipelines", "Remove recorded pipelines by pipeline_id.",
             {"type": "object", "properties": {"pipeline_ids": {"type": "array", "items": {"type": "string"}}},
              "required": ["pipeline_ids"]})(guarded(lambda a: text(tb.remove_pipelines(a["pipeline_ids"])))),
        tool("set_uncertain", "Record lines you left out or doubt, for a person to review: each entry is one feature (one "
             "or more through-lines) with the reason. They go to the result's `uncertain` layer, not to the pipelines. A "
             "line in a recorded pipeline cannot be added (a doubtful pipeline keeps a low confidence instead); a line "
             "you later record in a pipeline leaves its uncertain entry. Give uncertain_id to replace an entry.",
             {"type": "object", "properties": {"entries": {"type": "array", "items": _UNCERTAIN}},
              "required": ["entries"]})(guarded(lambda a: text(tb.set_uncertain(a["entries"])))),
        tool("remove_uncertain", "Remove uncertain entries by uncertain_id.",
             {"type": "object", "properties": {"uncertain_ids": {"type": "array", "items": {"type": "string"}}},
              "required": ["uncertain_ids"]})(guarded(lambda a: text(tb.remove_uncertain(a["uncertain_ids"])))),
        tool("list_pipelines", "What you have recorded so far: the pipelines and the uncertain entries.", {"type": "object", "properties": {}})(
            guarded(lambda a: text(tb.list_pipelines()))),
        tool("finish", "Call once when the work is done. summary: what you did, what is uncertain, what you left out and why.",
             {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]})(
            guarded(lambda a: text(tb.finish(a["summary"])))),
    ]
    return create_sdk_mcp_server(name=name, version="1.0.0", tools=tools), [f"mcp__{name}__{t}" for t in TOOL_NAMES]

