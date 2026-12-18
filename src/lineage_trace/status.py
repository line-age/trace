"""Knowing at every moment where a run is.

LangGraph writes a node's result into the state when the node has finished. To also see a node while it runs,
every node is wrapped by `tracked`: it writes `status.json` in the run folder when the node starts, when it reports
progress, and when it ends or fails. `status.json` is rewritten whole each time:

    {"run_id": ..., "image": ..., "stage": "extracting_text", "running": ["extract_text"],
     "nodes": {"load_image": {"status": "completed", "seconds": 6.1, ...},
               "extract_text": {"status": "running", "progress": {"done": 12, "total": 54, "what": "tiles"}, ...}},
     "updated": "2026-12-18T12:00:00"}

The same facts reach the state as `stage` and `stages` when the node returns, and a caller that streams the graph
gets the progress as custom events."""
from __future__ import annotations

import functools
import json
import os
import threading
import time
from pathlib import Path

from .state import FAILED, NODE_STAGE, STAGES

_lock = threading.Lock()


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def read_status(run_dir: str | Path) -> dict:
    f = Path(run_dir) / "status.json"
    return json.loads(f.read_text()) if f.exists() else {}


def _update(run_dir: Path, fn) -> dict:
    with _lock:
        s = read_status(run_dir)
        s.setdefault("nodes", {})
        fn(s)
        nodes = s["nodes"]
        running = [n for n, v in nodes.items() if v.get("status") == "running"]
        failed = [n for n, v in nodes.items() if v.get("status") == "failed"]
        stopped = [n for n, v in nodes.items() if v.get("status") == "stopped"]
        done = [n for n, v in nodes.items() if v.get("status") == "completed"]
        if running:
            stage = max((NODE_STAGE[n] for n in running), key=STAGES.index)
        elif failed:
            stage = FAILED
        elif stopped:                        # stopped by the caller part-way: the stage it was in
            stage = max((NODE_STAGE[n] for n in stopped), key=STAGES.index)
        elif "package_results" in done:
            stage = "completed"
        elif done:
            stage = max((NODE_STAGE[n] for n in done), key=STAGES.index)
        else:
            stage = "received"
        s.update(stage=stage, running=running, updated=_now())
        if failed:
            s["failed"] = failed
        else:
            s.pop("failed", None)
        f = run_dir / "status.json"
        tmp = run_dir / "status.json.tmp"
        tmp.write_text(json.dumps(s, indent=1))
        try:
            os.replace(tmp, f)
        except OSError:                      # folders where a file cannot be replaced by renaming
            f.write_text(json.dumps(s, indent=1))
        return s


def init_status(run_dir: str | Path, run_id: str, image_path: str) -> None:
    """a fresh status.json: a run that starts again under an old name does not show the old run's nodes"""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    def fresh(s):
        s.clear()
        s.update(run_id=run_id, image=str(image_path), nodes={})
    _update(run_dir, fresh)


def mark_stopped(run_dir: str | Path) -> None:
    """the process is being stopped: nodes that were running are marked `stopped` (they start again on continuing)"""
    def fn(s):
        for v in s["nodes"].values():
            if v.get("status") == "running":
                v.update(status="stopped", finished=_now())
    _update(Path(run_dir), fn)


def progress(state: dict, node: str, done: int, total: int, what: str = "") -> None:
    """report progress inside a node: into status.json and to whoever streams the graph (stream_mode="custom")"""
    p = dict(done=int(done), total=int(total), what=what)
    _update(Path(state["run_dir"]), lambda s: s["nodes"].setdefault(node, {}).update(progress=p))
    try:
        from langgraph.config import get_stream_writer
        get_stream_writer()(dict(node=node, stage=NODE_STAGE[node], progress=p))
    except Exception:                        # not running inside a graph (a node called directly)
        pass


def tracked(node: str):
    """wrap a node function: status.json on start / end / failure, and `stage` + `stages` into the state"""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(state):
            run_dir = Path(state["run_dir"])
            t0, started = time.time(), _now()
            _update(run_dir, lambda s: s["nodes"].__setitem__(node, dict(status="running", started=started)))
            try:
                out = dict(fn(state) or {})
            except BaseException as e:
                err = f"{type(e).__name__}: {e}"
                _update(run_dir, lambda s: s["nodes"][node].update(status="failed", finished=_now(), error=err,
                                                                    seconds=round(time.time() - t0, 1)))
                raise
            info = dict(status="completed", started=started, finished=_now(), seconds=round(time.time() - t0, 1))
            _update(run_dir, lambda s: s["nodes"][node].update(info))
            out["stages"] = {node: info}
            out["stage"] = "completed" if node == "package_results" else NODE_STAGE[node]
            return out
        return wrapper
    return deco
