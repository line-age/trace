"""Node 5 - build_prompt: the agent's folder and its task prompt, filled with what was measured on this sheet.

Input: the prep measurements of preprocess_lines (`prep/`), the through-lines and labels of extract_lines and
extract_text, the run's instructions and extra files, and the prompt template (settings.agent.prompt_file).
Output, in the run folder:

  prep/09_summary/summary.md   the prep summary (step 09 of the prompt kit), next to the other prep steps
  agent/                       the agent's folder (agent/workspace.py): tables, overviews, the caller's files
  agent/prep/                  the prep outputs the agent may open (pictures, tables, JSON; no masks). The agent's
                               file tools stay inside agent/, so they are copied there
  agent/prompt_task.md         the filled task prompt: the first message identify_pipelines sends

The template is filled by plain string replacement (it holds literal JSON braces, so no str.format):

  {LABEL}          the map id
  {PREP_SUMMARY}   the prep summary, its headings moved below the prompt's own (as the kit's fill_prompt.py does);
                   a short note when the prep did not run or failed
  {INSTRUCTIONS}   the run's instructions, marked as the caller's reading of the sheet, and the caller's files. A
                   template without this placeholder gets the same section at its end, so nothing the caller gave
                   is dropped
  {REFERENCE_LINES} {BOUNDARY_RULE} {REFERENCE_CHECK} {REFERENCE_SUMMARY}
                   the run's reference files (start_input: states, counties): a section with, per file, how many
                   lines, how many through-lines carry the flag (`on_state_border`, `on_county_line`), and whether
                   07_offset found the lines printed on the sheet (then the flag uses them shifted onto the print);
                   the boundary rule, the check with the overlay `support`, the finish-summary item. Without a state
                   or county file they are prompt v1's text (the section and the two additions empty), so the
                   prompt is the one of a run before these files existed (`reference_values`; {STATES} and
                   {COUNTIES} hold the per-file lines on their own)
  {PREP_OUTPUTS} {OVERVIEW} {COLOUR_SOURCES} {FIND_LINES} {TILES} {FACE_RULE} {LEFTOVER_QUERY}
                   the parts of the prompt that name prep files or the prep's columns (`ink_id`, `face_share`),
                   written for the prep steps that finished (`prep_values`). Without the prep, or after a failed
                   step, the agent is not sent to a file or a filter that is not there

A placeholder left unfilled ({NAME} in capitals) stops the run: the prompt would reach the agent with a hole in it.
The template's first HTML comment (notes for whoever edits it) is not sent.

A missing template stops the run only when the agent is to run. With agent.mode = skip the run goes on without
`agent/prompt_task.md` (the summary and the agent's folder are still written) and says so in a warning: a run for
the candidate lines needs no prompt. When the template is there, skip mode builds the prompt like any run, so it
can be read before an agent run is paid for."""
from __future__ import annotations

import math
import re
import shutil
import textwrap
from pathlib import Path

from .. import prep
from ..agent import workspace
from ..prep import summary as prep_summary

COPY_SUFFIXES = {".json", ".csv", ".jpg", ".png", ".md"}       # small files the agent can read; masks stay out
NO_INSTRUCTIONS = "None given for this sheet: decide every symbol from the map, and give your evidence."
PLACEHOLDER = re.compile(r"\{([A-Z][A-Z0-9_]*)\}")


def summary_for_prompt(text: str) -> str:
    """the prep summary below the prompt's headings: its title dropped, `## ` sections made `#### `"""
    out = []
    for line in text.splitlines():
        if line.startswith("# "):
            continue
        out.append("#### " + line[3:] if line.startswith("## ") else line)
    return "\n".join(out).strip()


def instructions_block(instructions: str, files: list[str]) -> str:
    parts = []
    if (instructions or "").strip():
        parts.append("Notes from the person who started this run. They are that person's reading of this sheet, not "
                     "measurements: follow them unless the map shows they can't be right; then follow the map and say so "
                     "in your summary.\n\n" + instructions.strip())
    else:
        parts.append(NO_INSTRUCTIONS)
    if files:
        parts.append("Files given for this sheet (read them first):\n" + "\n".join(f"- `inputs/{f}`" for f in files))
    return "\n\n".join(parts)


def fill(template: str, values: dict[str, str]) -> str:
    """the template with its first HTML comment removed and its placeholders replaced; raises if one is left"""
    text = re.sub(r"\A\s*<!--.*?-->\s*", "", template, count=1, flags=re.S)
    if "{INSTRUCTIONS}" not in text and values.get("INSTRUCTIONS", NO_INSTRUCTIONS) != NO_INSTRUCTIONS:
        text = text.rstrip() + "\n\n## From the person who started this run\n\n{INSTRUCTIONS}\n"
    left = sorted(set(PLACEHOLDER.findall(text)) - set(values))
    if left:
        raise ValueError(f"the prompt template has placeholders nothing fills: {', '.join('{' + k + '}' for k in left)} "
                         f"(fillable: {', '.join('{' + k + '}' for k in values)})")
    # one pass over the template: text that comes in with a value is never read as a placeholder
    return PLACEHOLDER.sub(lambda m: values[m.group(1)], text).strip() + "\n"


ROWS = {   # prep step -> (what it holds, main files), as the agent sees them in agent/prep/
    "03_frame": ("The neat line and the map face inside it. Panels (legend, title, index) are not detected: you find "
                 "them", "`layout.json`, `overview_layout.jpg`"),
    "04_colours": ("Ink colours, numbered by size, with a sample each (scan left, that colour right)",
                   "`clusters.json`, `palette.png`, `colour_<id>_sample.jpg`"),
    "05_scales": ("Per colour: stroke widths, text height, dash length and gap", "`profile.json`"),
    "06_tiles": ("Overview with a named tile grid, and the tile windows", "`overview_grid.jpg`, `crops.csv`"),
    "07_offset": ("Offset of the printed lines from each reference line set (the run's state and county files; the "
                  "1-degree graticule on a map in degrees), matched or not", "`offset.json`, `montage_<ref>.jpg`, "
                  "`vectors_<ref>.jpg`"),
    "08_type": ("Role of each colour (line, light, area, edge, speckle), how much line each line ink draws, and a "
                "picture of each line ink", "`map_type.json`, `lines_<ids>.jpg`"),
    "09_summary": ("The summary below", "`summary.md`"),
}


def prep_values(info: dict | None, summary_file: str | None) -> dict[str, str]:
    """the prompt's prep-dependent parts, for the steps that finished (the steps stop at the first failure)"""
    done = set((info or {}).get("steps") or [])
    if summary_file:
        done.add("09_summary")
    face, inks, tiles = "03_frame" in done, "04_colours" in done, "06_tiles" in done
    if not done & set(ROWS):
        why = (info or {}).get("error") or {}
        head = ("No measurements of the sheet were made for this run, and there is no prep folder"
                + (f" (prep step {why['step']} failed: {why['error']})" if why else "") + ". `lines.csv` has no "
                "colour ids or map face (`ink_id` is 0, `face_share` empty) and `sheet.json` no inks or map face: "
                "work from the scan (`map_overview.jpg`, `view_map`) and the tables.")
    else:
        head = ("The measurements are in `prep/`, one folder per step. Their main results are in "
                "`<prep_measurements>` below: start from them instead of measuring again. They were made without "
                "reading the map's meaning, so they are not answers: check what you rely on by looking. Open the files "
                "only for what you need to check.")
        if info.get("error"):
            head += (f" Prep step {info['error']['step']} failed ({info['error']['error']}): the steps from there on "
                     "are missing, and so is the summary.")
        rows = ["| Folder | What it holds | Main files |", "|---|---|---|"]
        rows += [f"| `{k}` | {what} | {files} |" for k, (what, files) in ROWS.items() if k in done]
        ids = [s for s in (("the colour ids are the `ink_id` of `lines.csv` and `sheet.json`" if inks else ""),
                           ("`face_share` is measured against the map face of `03_frame`" if face else "")) if s]
        head += "\n\n" + "\n".join(rows)
        if ids:
            head += "\n\n" + "; ".join(ids)[0].upper() + "; ".join(ids)[1:] + "."
        head += ("\n\nWhat the measurements don't decide: which colour carries the pipelines, what each colour means "
                 "(one ink can serve several symbols), and where the legend and other panels are. Known limits: the ink "
                 "mask holds tints and speckle as well as lines; dash detection is weak (dash-dot patterns are missed).")
    if inks:
        pics = "`prep/04_colours/palette.png`, the colour samples" + (", `prep/08_type/lines_<ids>.jpg`" if "08_type" in done else "")
        traits = ("their roles and widths" if "08_type" in done else "their widths" if "05_scales" in done else "")
        colours = f"the colours in the measurements ({pics})" + (f" and {traits}" if traits else "")
    else:
        colours = "the colour of the lines (`color` and `color_name` in `lines.csv`) and what you see"
    if inks and face:
        find = ("by the pipeline colours (`ink_id`) inside the map face (`min_face_share`), with `color_name` as a "
                "second check, and look for lines in the pipeline style that the colour filter missed (`ink_id` 0, or "
                "a line printed over another colour).")
        left = "`find_lines` with `ink_id`, `min_face_share` and `in_pipeline` false"
    elif face:
        find = "by `color_name` (a rough word for the colour: check it by looking) inside the map face (`min_face_share`)."
        left = "`find_lines` with `color_name`, `min_face_share` and `in_pipeline` false"
    else:
        find = "by `color_name` (a rough word for the colour: check it by looking)."
        left = "`find_lines` with `color_name` and `in_pipeline` false"
    if tiles:
        tile = "the tile windows are in `prep/06_tiles/crops.csv`" + (
            ", and the tile map in `<prep_measurements>` shows which tiles hold only margin." if summary_file else ".")
    else:
        tile = "take windows of about 1000 px across, row by row."
    return dict(PREP_OUTPUTS=head,
                OVERVIEW=("the overview with the tile grid (`prep/06_tiles/overview_grid.jpg`)" if tiles
                          else "the overview (`map_overview.jpg`)"),
                COLOUR_SOURCES=colours, FIND_LINES=find, TILES=tile,
                FACE_RULE=("one that lies mostly outside the map face (low `face_share`)" if face
                           else "one in the margin outside the map's neat line"),
                LEFTOVER_QUERY=left)


REFERENCES = (("states", "on_state_border", "state border", "state borders"),
              ("counties", "on_county_line", "county line", "county lines"))


V1_BOUNDARY_RULE = ("- Being near a boundary doesn't settle what a line is: decide by its printed style, and say where a "
                    "pipeline and\n  a boundary can't be told apart. Lines with `on_state_border` follow a modern state "
                    "border or coast: look at\n  each one before you record it.")
REFERENCE_INTRO = ("Lines from files given with this run, to help recognise printed boundaries. They may be modern or "
                   "simplified,\nand offset from the print. The map alone is enough to do the task: if a file is not "
                   "given, or the map doesn't\nprint what it holds, say so and skip what depends on it.")


def reference_values(state: dict, settings) -> dict[str, str]:
    """{REFERENCE_LINES}, {BOUNDARY_RULE}, {REFERENCE_CHECK}, {REFERENCE_SUMMARY}, and {STATES}, {COUNTIES}: what
    the run was given and what was found, from extract_lines (`lines.references`)"""
    from pyproj import CRS
    support = state.get("support_files") or {}
    used = (state.get("lines") or {}).get("references") or {}
    img = state.get("image") or {}
    deg = settings.lines.border_buffer_deg
    if img.get("crs") and CRS.from_user_input(img["crs"]).is_geographic and img.get("transform"):
        buf = deg / abs(img["transform"][0])
    else:
        buf = deg * 111.32 / img["km_per_px"] if img.get("km_per_px") else None
    within = f"within about {buf:.0f} px of" if buf else "close to"
    out = {}
    for name, flag, noun, nouns in REFERENCES:
        key = name.upper()
        u = used.get(name)
        # `on_county_line` exists only when the counties file gave lines (extract_lines); `on_state_border` always
        false = f": `{flag}` is false for every line." if name == "states" else "."
        if not support.get(name):
            out[key] = f"Not given for this run{false}"
            continue
        if not u:
            out[key] = f"`{Path(support[name]).name}` was given, but none of its lines were used{false}"
            continue
        n = u.get("features", u["n_lines"])
        t = f"`{u['file']}`: {n} feature{'s' if n != 1 else ''} in the map extent"
        if u.get("date") is not None:                   # only a dated file is filtered by the run's map date
            t += f", {u['kept']} of them valid on {u['date']} (the run's map date) and used"
        t += "."
        for w in u.get("warnings", []):
            t += f" Warning: {w}."
        t += f" {u.get('n_flagged', 0)} through-lines have `{flag}` (at least 70 % of the line {within} a {noun})."
        if u.get("shifted"):
            short, turns = shift_text(u)
            t += f" Step 07 found the {nouns} printed on the sheet ({short}): the "\
                 f"flag and `view_map` overlay `support` use the lines shifted onto the print.{turns} Look at "\
                 f"`prep/07_offset/montage_{name}.jpg` before relying on them."
            if u.get("one_direction"):
                t += " The shift was measured across the lines only, not along them."
        elif "matched" in u:
            t += (f" Step 07 did not find them printed on the sheet (not matched): the sheet may not print {nouns}, or "
                  f"prints them differently. The flag uses the lines as the file has them; check by looking.")
        else:
            t += " Their offset from the print was not measured: the flag uses the lines as the file has them."
        out[key] = t
    if not any(support.values()):           # prompt v1's text: the run is the one it was before these files
        return dict(out, REFERENCE_LINES="", BOUNDARY_RULE=V1_BOUNDARY_RULE, REFERENCE_CHECK="", REFERENCE_SUMMARY="")
    flags = "`on_state_border` or `on_county_line`" if "counties" in used else "`on_state_border`"
    bullets = [wrap(f"- State borders: {out['STATES']}"), wrap(f"- County lines: {out['COUNTIES']}")]
    return dict(out,
                REFERENCE_LINES=f"## Reference lines\n\n{REFERENCE_INTRO}\n\n" + "\n".join(bullets) + "\n\n",
                BOUNDARY_RULE=wrap("- Reference lines only help recognise printed boundaries. Being near one doesn't "
                                   "settle what a line is: decide by its printed style, and say where a pipeline and a "
                                   f"boundary can't be told apart. Lines with {flags} follow a reference line: look at "
                                   "each one before you record it. Don't move your choices to fit a reference line."),
                # these two continue lines of v1 whose wrapping must stay as it is (v1's text without the files);
                # "boundary." + REFERENCE_CHECK is 108 characters, within WIDTH
                REFERENCE_CHECK=" Where your pipelines run near the reference lines, look at them with `view_map` overlay `support`.",
                REFERENCE_SUMMARY="the\n   reference lines you relied on, and whether they match the print; ")


WIDTH = 112                                  # the widest line of the prompt templates


def wrap(bullet: str) -> str:
    """a Markdown bullet wrapped like the template's"""
    return textwrap.fill(bullet, WIDTH, subsequent_indent="  ", break_long_words=False, break_on_hyphens=False)


def shift_text(u: dict) -> tuple[str, str]:
    """07's shift of a reference, in words that agree with the summary's "Shift at the windows: median dx, dy":
    (in the brackets after "matched", a sentence of its own or ""). The median length of the shift and the length of
    the median (dx, dy) agree when the shift points one way across the sheet; when it turns (the length of the
    median is under 3/4 of the median length), the sentence gives both."""
    n = u["shift_median_px"]
    if "shift_dx" not in u:
        return f"matched, median shift {n} px", ""
    dx, dy = u["shift_dx"], u["shift_dy"]
    parts = f"dx {dx:+.0f}, dy {dy:+.0f} px"
    if math.hypot(dx, dy) >= 0.75 * n:
        return f"matched, median shift {n} px: {parts}", ""
    return "matched", (f" The shift turns across the sheet: it is {n} px long at the median window, but the median "
                       f"of each part is {parts}; the 3 x 3 cells under Offsets (07) show how it varies.")


def _summary(state: dict) -> tuple[str | None, str, list[str]]:
    """(summary file, text for the prompt, warnings)"""
    info = state.get("prep")
    if not info:
        return None, "No prep measurements for this run (the prep steps are switched off). Measure what you need by looking.", []
    need = {"01_inputs", "02_ink", "03_frame", "04_colours", "05_scales", "06_tiles", "08_type"}
    missing = sorted(need - set(info.get("steps") or []))
    if missing:
        why = (info.get("error") or {}).get("error", "")
        return None, (f"No prep summary for this run: prep step {missing[0]} did not finish{f' ({why})' if why else ''}. "
                      "Measure what you need by looking."), []
    ctx = prep.Ctx(label=state["run_id"], map=state["image_path"], root=Path(info["dir"]))
    try:
        path = prep_summary.run(ctx)
    except Exception as e:                       # noqa: BLE001 - the agent can work without it; the run says so
        return None, "No prep summary for this run: it could not be written. Measure what you need by looking.", \
            [f"prep summary (09) failed: {type(e).__name__}: {e}"]
    return str(path), summary_for_prompt(Path(path).read_text()), []


def _copy_prep(info: dict | None, ws: Path) -> int:
    """the prep outputs the agent may open, into agent/prep/ (same folder names)"""
    dst_root = ws / "prep"
    if dst_root.exists():
        shutil.rmtree(dst_root)
    if not info or not Path(info.get("dir", "")).is_dir():
        return 0
    n = 0
    for src in sorted(Path(info["dir"]).glob("*/*")):
        if src.is_file() and src.suffix.lower() in COPY_SUFFIXES and src.name != "step.json":
            dst = dst_root / src.parent.name / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            n += 1
    return n


def run(state: dict, settings) -> dict:
    ws = workspace.build(state, settings)
    pf = Path(settings.agent.prompt_file)
    missing = not pf.is_file()
    if missing and settings.agent.mode != "skip":
        raise FileNotFoundError(f"task prompt for the agent not found: {pf} (settings: agent.prompt_file)")
    summary_file, summary_text, warnings = _summary(state)
    n_copied = _copy_prep(state.get("prep"), ws)
    if missing:
        (ws / "prompt_task.md").unlink(missing_ok=True)        # never leave an older run's prompt to be read as this one
        return dict(prompt=dict(workspace=str(ws), task=None, template=str(pf), placeholders=[], summary=summary_file,
                                prep_files_copied=n_copied, characters=0),
                    warnings=warnings + [f"task prompt not built: template not found: {pf} (settings: agent.prompt_file); "
                                         "the agent is skipped, so the run goes on"])
    files = [Path(f).name for f in state.get("extra_files") or []]
    values = dict(LABEL=state["image"]["map_id"], PREP_SUMMARY=summary_text,
                  INSTRUCTIONS=instructions_block(state.get("instructions") or "", files),
                  **prep_values(state.get("prep"), summary_file), **reference_values(state, settings))
    template = pf.read_text()
    used = [k for k in values if "{" + k + "}" in template]
    task = fill(template, values)
    (ws / "prompt_task.md").write_text(task)
    out = dict(prompt=dict(workspace=str(ws), task=str(ws / "prompt_task.md"), template=str(pf), placeholders=used,
                           summary=summary_file, prep_files_copied=n_copied, characters=len(task)))
    if warnings:
        out["warnings"] = warnings
    return out
