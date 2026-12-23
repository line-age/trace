# trace

Lineage candidate line tracing from georeferenced maps.

Part of [Lineage](https://github.com/line-age/controlplane). What this component takes in,
what it puts out, and what it depends on are described in the controlplane's
[components.md](https://github.com/line-age/controlplane/blob/main/components.md#trace);
this README says how it is built.

Work is tracked in the [Trace](https://github.com/orgs/line-age/projects/5) project. The
team lead is [@tisljaricleo](https://github.com/tisljaricleo). If that changes, the
[controlplane's table](https://github.com/line-age/controlplane#projects-and-leads) is updated first.

## What is here

`lineage_trace`: a stateful [LangGraph](https://langchain-ai.github.io/langgraph/) workflow that takes one
georeferenced map image and writes the oil and gas pipelines on it as a GeoPackage.

```mermaid
graph LR
  S([image]) --> L[load_image]
  L --> PL[preprocess_lines<br/>+ prep steps]
  L --> PT[preprocess_text]
  PT --> ET[extract_text]
  PL --> EL[extract_lines]
  ET --> EL
  EL --> B[build_prompt]
  B --> A[identify_pipelines<br/>Claude agent]
  A --> P[package_results]
  P --> G([pipelines.gpkg])
```

| Node | Stage | What it does | Method |
|---|---|---|---|
| `load_image` | `loading_image` | Reads the image, refuses it if it is not georeferenced 8-bit RGB, masks the scan collar, measures the sheet (printing screens, line width, share of coloured ink) | |
| `preprocess_lines` | `preprocessing` | Ink mask of the whole sheet: which pixels are drawn linework. Then the prep steps of the prompt kit measure the sheet: paper and ink, map face, ink colours, stroke widths and dashes, tile grid, role of each colour (`prep/`) | `ink_lines_v3` / `v2`, no weights; prep: the kit's v2h5 steps |
| `preprocess_text` | `preprocessing` | Tiles the sheet and makes the page variants the OCR reads (lines painted out, black ink only, colour layers); picks the OCR passes for this kind of sheet | |
| `extract_text` | `extracting_text` | Runs the text models, turns their readings into labels (voting, gazetteer, number rules) | PP-OCRv6 medium + small, docTR on small sheets |
| `extract_lines` | `extracting_lines` | Removes lettering from the ink mask with the text boxes, traces centre-lines, joins them across junctions into through-lines; gives each line its ink colour and its share inside the map face, from the prep | `ink_centerline`, no weights |
| `build_prompt` | `building_prompt` | Writes the prep summary (`prep/09_summary/`), the agent's folder, and its task prompt filled with this sheet's measurements and the run's instructions (`agent/prompt_task.md`) | the kit's step 09; plain placeholder filling |
| `identify_pipelines` | `identifying_pipelines` | An agent decides which lines are pipelines, labels and joins them, and lists the lines it left out or doubts | Claude Agent SDK |
| `package_results` | `packaging_results` | Checks the agent's decisions and writes the GeoPackage | |

The two preprocessing nodes run side by side, because lines and text need different preprocessing and share
none of it. The two extraction nodes do not: the line tracer removes lettering with the boxes the text stage
finds, so `extract_lines` waits for `extract_text`. Lines take 15-30 s per map, text 8-10 minutes, so nothing is
lost by that. The prep steps in `preprocess_lines` do add to the run: `extract_text` starts when both
preprocessing nodes are done, and the prep takes 30-100 s on the four research maps (`preprocess_lines` 32-105 s
with it, against 7.5 s without it on the 1955 sheet).

The line and text methods are the final ones of the research phase (`lineage-tracing-models`: `ink_centerline`,
and the whole-map text runner in quality mode), with their code copied unchanged. See "Checked against the
research" below.

## Quick start

Step by step, for your own image: [QUICK-START.md](QUICK-START.md). In short:

Python 3.10 or newer and [uv](https://docs.astral.sh/uv/).

```
uv sync --extra dev --extra sqlite          # or: pip install -e ".[dev,sqlite]"
cp trace.example.yaml trace.yaml            # set weights_dir, and state_borders if you have the file
export ANTHROPIC_API_KEY=...                # for the agent; not needed with --agent skip

uv run lineage-trace run ../maps/1955_NG_G3701-P4-1955-U5_modified.tif \
    --run-id fpc1955 \
    --instructions "FPC map of major natural gas pipelines, 1955. Numbers along lines refer to the company index." \
    --checkpoints sqlite
uv run lineage-trace status fpc1955         # from another terminal: where is it
```

Optional reference lines: `--states FILE` (state borders; default: the setting `lines.state_borders`) and
`--counties FILE` (county lines for the map's time), each a file of lines or polygons in any format GDAL reads, and
`--map-date yyyymmdd` to keep only the records of a dated county file that are valid on that date. See
[Reference lines](#reference-lines-state-and-county-files).

Models: the line tracer needs none. The text stage needs the OCR weights in `weights_dir`
(`ppocr_big/`, `ppocrv5/`, `doctr/`). The research folder `lineage-tracing-models/weights` has them and can be
used as it is; `scripts/download_models.sh` fetches the same files.

`--agent skip` runs everything except the agent: the result then holds the traced lines and the text, and an
empty `pipelines` layer. `--text-mode fast` takes 1-1.5 minutes for the text instead of 8-10, with clearly weaker
text (see the research notes).

From Python:

```python
from lineage_trace import Settings, build_graph, start_input, current_stage

settings = Settings.load("trace.yaml")
graph = build_graph(settings)                      # pass checkpointer=... to keep the state somewhere else
cfg = {"configurable": {"thread_id": "fpc1955"}}
state = graph.invoke(start_input("sheet.tif", settings, run_id="fpc1955",
                                 instructions="dotted red is gas, ignore the rest",
                                 extra_files=["legend.png"]), cfg)
state["result"]["gpkg"]
```

## Input

- **The image**: anything GDAL opens, 8-bit RGB, with a CRS and a geotransform. Any CRS works; the research
  sheets are EPSG:4326.
- **`instructions`** (optional): which symbols mean what on this sheet, in words. Goes to the agent.
- **`extra_files`** (optional): files handed to the agent as they are: a legend crop, a company index, notes.

## Output

`<work_dir>/runs/<run-id>/pipelines.gpkg`, all layers in the CRS of the image:

| Layer | Geometry | Content |
|---|---|---|
| `pipelines` | MultiLineString | One feature per pipeline: `pipeline_id`, `commodity`, `status`, `operator`, `label`, `confidence`, `evidence`, `attributes` (JSON), `length_km`, `n_lines`, `n_parts`, `max_bridge_px`, `source_line_ids` (JSON), `map_id` |
| `uncertain` | MultiLineString | Lines the agent left out or doubted, for a person to review: `uncertain_id`, `reason`, `label`, `length_km`, `n_lines`, `n_parts`, `source_line_ids` (JSON), `map_id` |
| `text` | Polygon | One feature per label read on the map: `text`, `kind` (number, place, county, state, known, word, other), `conf`, `votes`, `ocr_text`, `angle_deg`, `height_px`, `lon`, `lat` |
| `candidate_lines` | LineString | Every traced through-line with its attributes (`color`, `ink_id`, `ink_share`, `face_share`, `on_state_border`, `on_county_line` (with a counties file), `n_junctions`, `n_bends`, `parallel_run`, `max_join_px`, ...), the `pipeline_id` it went to and the `uncertain_id` it is in, if any |
| `junction_pieces` | LineString | Centre-line inside junctions that no through-line accounts for |

Text is a layer of the same GeoPackage, as polygons: the box keeps the position, size and angle of the
lettering, opens in QGIS over the scan next to the lines, and labels can be joined to lines by distance. The
same table is also written as `text/text.csv`.

The last two layers are for review; `output.include_candidates: false` leaves them out.

Next to the GeoPackage the run folder keeps what each node produced: `prep/` (the prep steps, see below), `lines/`
(ink mask, pieces, through-lines),
`text/` (page variants, cached readings, labels), `agent/` (the agent's workspace, `prompt_task.md`,
`decisions.json`, `transcript.jsonl`), `status.json`, `result.json`, and PNG previews.

## Prep: measurements of the sheet

`preprocess_lines` also runs the preparation steps of the prompt kit (v2h5, `src/lineage_trace/prep/`; settings
`prep.enabled`). They measure the sheet before anything is decided about it, with no fixed values that fit one
sheet only, and write `<run>/prep/<NN_step>/` with the kit's folder and file names and a `step.json` per step
(each parameter tagged with where its value comes from):

| Step | What it measures | Main outputs |
|---|---|---|
| `01_inputs` | size, CRS, warp fill; the run's state / county files reprojected, clipped to the map, polygons turned into their boundary lines, dated records filtered by the map date | `inputs.json`, `fill.npz`, `support_<name>.gpkg` |
| `02_ink` | paper colour, global and local; ink = colour distance to the local paper above the paper's own noise | `ink.npz`, `strength.npy`, `paper_small.npz` |
| `03_frame` | neat line, its band, the map face; no closed frame = whole scanned area | `face.npz`, `layout.json`, `overview_layout.jpg` |
| `04_colours` | ink colours from histogram modes in Lab with a valley test; per colour: isolated share, drop below paper, touching colours | `labels.npy`, `clusters.json`, `palette.png`, `colour_<k>_sample.jpg` |
| `05_scales` | per colour: stroke widths, letter height, dash length and gap | `profile.json` |
| `06_tiles` | overview and the 1024 px tile grid (no tile images: the agent uses `view_map`) | `overview_grid.jpg`, `crops.csv` |
| `08_type` | role of each colour (line, light, area, edge, speckle, not ink), centre-line length per line ink | `map_type.json`, `lines_<ids>.jpg` |
| `07_offset` | offset of the printed lines from each reference (the state / county files, and the 1-degree graticule on a map in degrees): a smooth shift field fitted on straight windows, matched or not. Only when the run has a state or county file; runs last, so a failure costs only the offsets | `offset.json`, `<ref>_shifted.gpkg` (when matched), `montage_<ref>.jpg`, `vectors_<ref>.jpg`, `windows.csv` |
| `09_summary` | one page of the above for the agent's prompt, with a map of the tiles that hold map, little ink or margin (written by `build_prompt`) | `summary.md` |

What the rest of the workflow takes from them: per through-line `ink_id` (the colour of `04_colours` under most of
it), `ink_share` and `face_share` (`extract_lines`; filters of `find_lines`), and the table of inks and the map
face in the agent's `sheet.json`; the reference lines, shifted onto the print where 07 matched them
(`on_state_border`, `on_county_line`); the summary (09) in the agent's task prompt, and the pictures, tables and JSON
(no masks) in `agent/prep/`, where the agent can open them. If a step fails, the steps after it are skipped with a warning and the lines go
without those attributes. `prep/log.md` has every step's log.

The tracer keeps its own ink mask: the prep's ink mask is used only by the prep steps.

### Reference lines (state and county files)

A run can be given a file of state borders (`--states`, default `lines.state_borders`) and one of county lines
(`--counties`), lines or polygons in any format GDAL reads, and the map's date (`--map-date yyyymmdd`). A file
that is given but missing stops the run at the start. With the files:

- prep step 01 reprojects them to the map, clips them, turns polygons into boundary lines and, when the map date is
  given and the file has START / END date fields, keeps the records valid on that date (without a date, versions
  of the same unit that overlap the map are reported, not chosen). With a date it records how many it kept, and
  warns when an id is still repeated (dates that overlap) or an id of the map extent has no record valid on that
  date; the prep summary prints both;
- prep step 07 measures how far the printed lines sit from them; where it finds them printed (matched), the lines
  are shifted onto the print;
- `extract_lines` marks each through-line that lies for at least 70 % of its length within `lines.border_buffer_deg`
  of a state border (`on_state_border`) or a county line (`on_county_line`), using the shifted lines where 07 matched
  them. Without the prep it reads the files itself, unshifted;
- the agent gets the flags in `lines.csv` and as `find_lines` filters, the overlay `support` of `view_map` (the
  lines as the flags used them, with its pipelines), and a line in its task prompt per file: given or not, its
  features in the map extent (and for a dated file how many are valid on the map date), how many lines carry the
  flag, matched or not, and the shift as the prep summary gives it.

Without either file a run is the run it was before these inputs existed (phase 2): no step 07, no
`on_county_line` column, no overlay `support`, the same contract and tool descriptions, and the task prompt v2
fills to v1's text word for word (`tests/test_prompt.py` checks it). On 1924 the county flag marks about a
fifth of the traced lines (county lines there often follow rivers): it says "look at this line", not "this is no
pipeline".

## State: where a run is

A run is always in exactly one stage:

`received` → `loading_image` → `preprocessing` → `extracting_text` → `extracting_lines` → `building_prompt` →
`identifying_pipelines` → `packaging_results` → `completed` (or `failed`)

Three ways to see it:

- **`status.json`** in the run folder, rewritten when a node starts, reports progress, ends or fails. This is
  the live view: stage, the nodes running now, tiles or agent steps done, timings, the error if one failed.
  `lineage-trace status <run-id>` prints it.
- **The graph state**: `current_stage(graph, cfg)` returns the stage and the next nodes from LangGraph's own
  checkpoint; `state["stage"]` and `state["stages"]` hold the same after each step.
- **Streaming**: `graph.stream(..., stream_mode=["updates", "custom"])` yields every finished node and the
  progress inside the long ones.

The state carries paths and small facts only (`src/lineage_trace/state.py`). Images, masks and vectors are files
in the run folder. With a persistent checkpointer (`--checkpoints sqlite`, or your own) a run that stopped
continues from the stage it was in: `graph.invoke(None, cfg)`, or the same `run` command again. The text stage
also caches every tile's readings, so it never reads a tile twice.

## The agent

`build_prompt` prepares the folder `<run>/agent/`; `identify_pipelines`, the one node that calls the model, runs a
Claude agent (`claude-agent-sdk`) in it. The agent gets:

- tables of everything extracted (`lines.csv`, `junction_pieces.csv`, `text.csv`, `sheet.json`), overview pictures,
  the prep outputs it may open (`prep/`), and your extra files in `inputs/`;
- tools: `view_map` (look at any region, with the lines and their ids, the labels, its own selection, the
  run's state and county lines when it has them, or the bare scan), `find_lines`, `line_details`, `find_text`, `set_pipelines`, `remove_pipelines`, `set_uncertain`,
  `remove_uncertain`, `list_pipelines`, `finish`; plus read-only `Read`, `Glob`, `Grep` kept inside that folder;
- two prompts: the fixed contract (`src/lineage_trace/agent/contract.md`: workspace, tools, rules, decision
  format) as system prompt, and the **task prompt** `agent/prompt_task.md`.

The task prompt is a template (`prompts/generic-prompt-graph-v2.md`, setting `agent.prompt_file`) that
`build_prompt` fills for the run. It is the prompt kit's v2h5 prompt (branch `prompt-kit`), rewritten for this
graph's tools, and holds nothing about any one map. v1 (`generic-prompt-graph-v1.md`) is kept as it was run; v2
adds the reference lines, and without a state or county file it is v1 word for word. Its placeholders: `{LABEL}` (the map id), `{PREP_SUMMARY}` (the prep summary, or a note
that the prep did not run), `{INSTRUCTIONS}` (the run's `instructions`, marked as the caller's reading of the
sheet, which the agent follows unless the map shows otherwise, and the list of extra files), and four for the
reference files (`{REFERENCE_LINES}`, `{BOUNDARY_RULE}`, `{REFERENCE_CHECK}`, `{REFERENCE_SUMMARY}`: per file
what was found, and the rules that use them; v1's text when the run has none). A template without `{INSTRUCTIONS}` gets that section at its end; a placeholder nothing fills stops the
run. Its first HTML comment is for whoever edits it and is not sent.

Lines the agent could take for pipelines but leaves out or doubts (a dashed line the legend doesn't list, a line
no label names) are recorded with `set_uncertain` and a reason, and end up in the `uncertain` layer for a person
to review. A line is never in a pipeline and uncertain at once.

The agent selects, labels and joins lines by id. It never writes coordinates: all geometry in the result is the
tracer's. Its decisions go to `agent/decisions.json` (format in `src/lineage_trace/agent/decisions.py`), which
`package_results` checks again whoever wrote it. Lines of one pipeline whose ends are closer than
`agent.join_max_gap_px` (40) are connected with a straight piece; at a T junction the branch is taken
to the nearest point of the line it meets, and the two stay separate parts. `max_bridge_px` records the longest
such connection.

It has no shell, no web and no write access unless `agent.allow_python: true`, which adds a shell and should only
be used inside a sandbox.

## Checked against the research

Run on the four research maps (1919 and 1924 Kentucky, 1953 and 1955 FPC), 18 Dec 2026:

**Text** (quality mode): every label of the research runs is there, on every map. The research dropped numbers
above the largest entry of each sheet's index table (and above 150 where there is none); this workflow has no
such limit, so it keeps more:

| Map | Tiles | Labels | of which numbers | Research run (with the limit) |
|---|---|---|---|---|
| 1919 | 36 | 324 | 92 | 315 / 83 |
| 1924 | 32 | 581 | 178 | 529 / 126 |
| 1953 | 41 | 972 | 586 | 953 / 567 |
| 1955 | 63 | 989 | 580 | 975 / 566 |

With the limit switched on for the comparison, labels and counts per kind were identical to the research on all
four maps. What the limit had been removing: four pipeline labels `115` on the 1953 sheet (its limit was 114),
years, scale-bar figures, the degrees of the 1924 graticule, the figures of the 1924 production table, and
mis-readings. About half of the added numbers were read by one pass only; those are the doubtful ones
(`votes` = 1, lower `conf`).

**Lines**: given the research's text boxes, the tracer here returns exactly the research's pieces and
through-lines on all four maps (5897 / 1823, 14483 / 4517, 13721 / 2168, 7160 / 2324).

In this workflow the tracer gets its text boxes from the text stage instead (the research used a separate docTR
+ PP-OCRv5 pass). Which boxes to use was measured on the research's labelled crops, with the rule chosen on the
dev crops and then checked on the held-back ones (F1 of the centre-line pieces at 4 px / 2 px):

| Text boxes used to remove lettering | dev | held-back |
|---|---|---|
| Research: docTR + PP-OCRv5 pass | 91.5 / 89.4 | 92.4 / 90.2 |
| Every reading of the text stage | 90.8 / 88.4 | 91.8 / 89.5 |
| Kept labels only | 91.5 / 89.4 | 92.4 / 90.1 |
| Kept labels + anything two OCR passes found | 91.8 / 89.7 | 92.4 / 90.1 |
| **The same, with long lines of text cut up** (`lines.lettering_boxes: voted`, the default) | **91.7 / 89.6** | **92.5 / 90.2** |

Every reading is too much: single, unconfirmed readings sit on linework (a dash or a bend of a stream read as a
character) and cost about 5 points of completeness. The last row exists because PP-OCR boxes a whole line of text at once, and the tracer ignores
boxes longer than 200 px (a long box is usually a pipeline mis-read as text). The crops do not show it, but the
index of companies, legends and titles were being traced as thousands of short lines. A long box that holds at
least 1.3 characters per letter height of its length is a line of text and is cut into shorter boxes; that
removes the index lettering (1955: 8645 pieces without it, about 6850 with) at no cost on the crops.

So line quality on the crops is level with the research. The counts per map differ from the research's because
different lettering is removed:

| Map | Pieces | Through-lines | Junction pieces |
|---|---|---|---|
| 1919 | 6021 | 1839 | 2695 |
| 1924 | 14672 | 4478 | 4586 |
| 1953 | 13102 | 2069 | 3592 |
| 1955 | 6854 | 2227 | 2111 |

The crops are seven 640 px windows, none in a really dense area, so differences of a few tenths mean nothing.
In the dense Ohio-Pittsburgh area of the 1953 sheet the research's label-free coverage figure drops from 83 % to
77 % with these boxes. In a picture of what is lost, almost all of it is digits (67, 44, 105 ...) that the
research run had traced as lines and this one removes; a few short line stubs next to them are lost too.

**Agent**: not run against the Claude API here (no credentials in the build environment). What was checked: the
SDK starts with these options and stops at authentication; the tools answer through the SDK's tool server with
text and pictures; a scripted stand-in for the agent drives the same tools through the whole graph in the tests.

## Known limits

- The tracer traces all linework: pipelines, rivers, roads, borders, frames. Picking the pipelines is the agent's
  job. Task prompt v1 has been run by the agent on the 1919 and 1924 sheets; v2 (the default, with the reference
  lines) has not been run yet.
- The graticule is a reference of prep step 07 only on maps whose coordinates are in degrees, and 07 runs only
  with a state or county file. The state border
  file of the research (`ne_50m_admin_1_states_provinces_lines`) is modern and simplified: matched on all four
  maps, but measured across the lines only on 1919 and 1924 (`one_direction`).
- Limits of the research methods carry over: joins through bands of touching lines are plausible, not verified;
  packed thin lines on the 1953 sheet are joined wrongly in places; digits touching a line are still traced;
  text recall is about 78 % for numbers and town names, lower for letter-spaced names.
- One image is kept in memory per process (0.2-0.4 GB decoded; peak about 3.5-4 GB on the 1955 sheet). Run one
  sheet per process.
- The gazetteer and the number rules are for US maps.
- The map face (prep step `03_frame`) assumes a printed neat line. On a sheet without one, long lines that cross
  and close a loop round a fifth or more of the sheet are taken for the frame, the face is the inside of that loop,
  and the lines are then outside it (and the ink colours are measured only inside it). `tests/test_prep.py` shows
  the case. All four research maps have a neat line. Panels (legend, index) are not detected: the 1955 company
  index ends up outside the face, the 1953 one inside it.
- There is no upper limit on label numbers, so a piece of linework mis-read as a number is kept as a label
  (typically `votes` = 1 and `conf` around 0.7). Filter on `votes` and `conf` where that matters.

## Layout

```
src/lineage_trace/
  graph.py  state.py  status.py  settings.py  cli.py
  nodes/        one module per node
  lines/        ink mask, centre-lines, through-lines (research code)
  text/         page variants, OCR passes, label objects, gazetteer (research code)
  prep/         the prompt kit's prep steps: ink, frame, colours, scales, tiles, map type
  agent/        workspace, tools, decision file, SDK runner, contract.md
  raster.py  vector.py
QUICK-START.md                     how to run it on your own image
prompts/generic-prompt-graph-v2.md the agent's task prompt template (the default; v1 as it was run)
trace.example.yaml                 settings
examples/research_maps.yaml        per-map inputs for the four research maps
scripts/download_models.sh         OCR weights
tests/                             pytest; the whole graph on a synthetic sheet, no weights needed
groundtruth/                       (existing) stitching of the hand-traced natural gas lines
```

Tests: `uv run pytest`. With `TRACE_WEIGHTS_DIR` set, one more test runs the real OCR models.
