"""Command line.

    lineage-trace run SHEET.tif                      # the whole workflow -> <work>/runs/<run-id>/pipelines.gpkg
    lineage-trace run SHEET.tif --agent skip         # lines and text only (no Claude call)
    lineage-trace run SHEET.tif --run-id kgs1924 --instructions "red = gas, green = oil" --extra legend.png
    lineage-trace run SHEET.tif --run-id kgs1924 --checkpoints sqlite     # can be stopped and started again
    lineage-trace status kgs1924                     # where is the run
    lineage-trace graph                              # the graph as a Mermaid diagram

(`python -m lineage_trace ...` is the same.)"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path

from .graph import build_graph, current_stage, start_input
from .raster import map_id
from .settings import Settings
from .status import mark_stopped, read_status


def _text_or_file(v: str | None) -> str:
    if v and v.startswith("@"):
        return Path(v[1:]).read_text()
    return v or ""


def _checkpointer(kind: str, run_dir: Path):
    if kind == "memory":
        return None
    import sqlite3
    from langgraph.checkpoint.sqlite import SqliteSaver
    return SqliteSaver(sqlite3.connect(str(run_dir / "checkpoints.sqlite"), check_same_thread=False))


def cmd_run(a) -> int:
    s = Settings.load(a.config, **{"text.mode": a.text_mode, "agent.mode": a.agent, "agent.model": a.model,
                                   "work_dir": a.work, "weights_dir": a.weights})
    run_id = a.run_id or f"{map_id(a.image)}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = s.work_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    saver = _checkpointer(a.checkpoints, run_dir)
    graph = build_graph(s, checkpointer=saver)
    cfg = {"configurable": {"thread_id": run_id}}
    resume = saver is not None and bool(graph.get_state(cfg).next)      # a run of this name stopped part-way
    if resume:
        inp = None
    else:
        if saver is not None:
            saver.delete_thread(run_id)                                 # an earlier, finished run of this name
        inp = start_input(a.image, s, run_id=run_id, instructions=_text_or_file(a.instructions), extra_files=a.extra or [],
                          states=a.states, counties=a.counties, map_date=a.map_date)
    print(f"run {run_id}  ->  {run_dir}" + ("   (continuing)" if resume else ""), flush=True)

    def stop(signum, frame):
        # the nodes run in worker threads, which Python cannot interrupt: leave at once. Nothing is lost by that:
        # every file is written whole, and the state is checkpointed after each stage
        mark_stopped(run_dir)
        how = "give the same command again to continue" if saver is not None else "it was run without --checkpoints sqlite, so it starts again from the top (tiles already read are kept)"
        print(f"\nstopped; {how}", flush=True)
        os._exit(130)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    t0, last = time.time(), 0.0
    for mode, chunk in graph.stream(inp, cfg, stream_mode=["updates", "custom"]):
        if mode == "custom":
            p = chunk.get("progress", {})
            if time.time() - last > 10 or p.get("done") == p.get("total"):
                last = time.time()
                count = f"{p.get('done')}/{p['total']}" if p.get("total") else f"{p.get('done')}"       # no total: open-ended
                print(f"  [{chunk['stage']}] {chunk['node']}: {count} {p.get('what', '')}", flush=True)
        else:
            for node, upd in chunk.items():
                info = (upd or {}).get("stages", {}).get(node, {})
                print(f"[{(upd or {}).get('stage', '?')}] {node} finished in {info.get('seconds', '?')} s", flush=True)
    final = graph.get_state(cfg).values
    where = current_stage(graph, cfg)
    for w in final.get("warnings", []):
        print(f"warning: {w}")
    if where["stage"] != "completed":
        print(f"stopped in stage {where['stage']} (next: {where['next']})")
        return 1
    r = final["result"]
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(r["gpkg"], a.out)
    print(f"completed in {time.time() - t0:.0f} s: {r['n_pipelines']} pipelines ({r['pipelines_km']} km), layers {r['layers']}")
    print(a.out or r["gpkg"])
    return 0


def cmd_status(a) -> int:
    s = Settings.load(a.config, **{"work_dir": a.work})
    d = Path(a.run) if Path(a.run).is_dir() else s.work_dir / "runs" / a.run
    st = read_status(d)
    if not st:
        print(f"no run at {d}")
        return 1
    if a.json:
        print(json.dumps(st, indent=1))
        return 0
    print(f"{st.get('run_id')}: stage {st.get('stage')}" + (f", running {', '.join(st['running'])}" if st.get("running") else "")
          + f"   (updated {st.get('updated')})")
    for n, v in st.get("nodes", {}).items():
        p = v.get("progress")
        print(f"  {n:20s} {v.get('status', ''):10s} {str(v.get('seconds', '')):>7s} s"
              + ((f"   {p['done']}/{p['total']}" if p.get("total") else f"   {p['done']}") + f" {p.get('what', '')}" if p else "") + (f"   {v['error']}" if v.get("error") else ""))
    return 0


def cmd_graph(a) -> int:
    print(build_graph(Settings()).get_graph().draw_mermaid())
    return 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="lineage-trace", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="settings file (default: trace.yaml in the current folder, if there is one)")
    common.add_argument("--work", help="work folder (default: settings work_dir / TRACE_WORK)")

    r = sub.add_parser("run", parents=[common], help="run the workflow on one georeferenced image")
    r.add_argument("image")
    r.add_argument("--run-id", help="name of the run and of its folder (default: <image name>-<time>)")
    r.add_argument("--instructions", help="which symbols mean what on this sheet; text, or @file")
    r.add_argument("--extra", nargs="*", help="files handed to the agent as they are (legend crop, company index ...)")
    r.add_argument("--states", help="state borders (lines or polygons, any format GDAL reads) -> on_state_border; "
                                    "default: settings lines.state_borders")
    r.add_argument("--counties", help="county lines for the map's time (lines or polygons) -> on_county_line")
    r.add_argument("--map-date", help="the map's date, yyyymmdd: a dated county file (START/END fields) is filtered to it")
    r.add_argument("--text-mode", choices=["quality", "fast"])
    r.add_argument("--agent", choices=["claude", "skip"])
    r.add_argument("--model", help="model for the agent (default: the SDK's)")
    r.add_argument("--weights", help="folder with the OCR models (default: settings weights_dir / TRACE_WEIGHTS_DIR)")
    r.add_argument("--checkpoints", choices=["memory", "sqlite"], default="memory",
                   help="sqlite: keep the graph state in <run folder>/checkpoints.sqlite; the same command with the same "
                        "--run-id then continues a run that was stopped")
    r.add_argument("--out", help="also copy the result GeoPackage here")
    r.set_defaults(fn=cmd_run)

    st = sub.add_parser("status", parents=[common], help="where is a run")
    st.add_argument("run", help="run id or run folder")
    st.add_argument("--json", action="store_true")
    st.set_defaults(fn=cmd_status)

    gr = sub.add_parser("graph", help="print the graph (Mermaid)")
    gr.set_defaults(fn=cmd_graph)

    a = ap.parse_args(argv)
    sys.exit(a.fn(a))
