# Quick start: run it on your own image

You give the workflow one georeferenced map image. It gives you a GeoPackage with the pipelines an agent picked
out, every line it traced, and every label it read. This page takes you from a fresh copy of the code to that
file. What the workflow does inside is in [README.md](README.md).

## 1. What you need

- macOS or Linux, Python 3.10 or newer, and [uv](https://docs.astral.sh/uv/) (`brew install uv`).
- About 3 GB of disk for the Python packages and 0.4 GB for the text models.
- 4 GB of free memory for a sheet of 25-50 megapixels.
- For the agent step only: an Anthropic API key.
- Your image: 8-bit RGB, georeferenced (step 4 shows how to check).

No GPU is needed. Everything except the agent step runs on your machine.

## 2. Install

In the folder of this repository:

```
uv sync --extra sqlite
```

This creates `.venv/` with everything, including PyTorch, so the first time takes a few minutes. Check it:

```
uv run lineage-trace graph
```

It should print the graph as a Mermaid diagram.

## 3. Get the text models

The line tracer has no model files. The text stage does:

```
bash scripts/download_models.sh
```

That fills `weights/` with three folders:

| Folder | What | Size | Used by |
|---|---|---|---|
| `ppocr_big/` | PP-OCRv6 medium | 135 MB | quality mode |
| `doctr/` | docTR detector and recogniser | 200 MB | quality mode, sheets of up to 36 tiles |
| `ppocrv5/` | PP-OCRv5 mobile | 22 MB | fast mode |

If you already have these folders somewhere (the research folder `lineage-tracing-models/weights` has them),
skip the download and point at them instead: `--weights /path/to/weights` on the command line, or `weights_dir`
in `trace.yaml`.

## 4. Check your image

```
uv run rio info /path/to/sheet.tif
```

Look at three fields in the output:

- `"crs"` must name a coordinate system (for example `"EPSG:4326"`), not `null`. Any coordinate system works.
- `"count"` must be 3 or more (red, green, blue).
- `"dtype"` must be `"uint8"`.

If the CRS is missing, the image is a plain scan: georeference it first (in QGIS: Raster > Georeferencer) and
export it as a GeoTIFF. If it is 16-bit, export it as 8-bit RGB. The workflow refuses an image that fails these
checks and says which one failed.

## 5. First run, without the agent

Start with the quick mode, to see that everything works. It takes 1-2 minutes:

```
uv run lineage-trace run /path/to/sheet.tif --run-id my-sheet --text-mode fast --agent skip
```

Put the image path first, straight after `run`. You should see the stages go by:

```
run my-sheet  ->  .../work/runs/my-sheet
[loading_image] load_image finished in 0.8 s
[preprocessing] preprocess_text finished in 1.5 s
[preprocessing] preprocess_lines finished in 3.2 s
[extracting_text] extract_text finished in 54.6 s
[extracting_lines] extract_lines finished in 11.2 s
[building_prompt] build_prompt finished in 1.8 s
[identifying_pipelines] identify_pipelines finished in 0.3 s
[completed] package_results finished in 0.4 s
completed in 71 s: 0 pipelines (0 km), layers {'pipelines': 0, 'text': 178, 'candidate_lines': 1984, 'junction_pieces': 2786}
```

Zero pipelines is right here: `--agent skip` leaves out the step that picks them.

Then run it properly. Leave out `--text-mode fast` to get the quality text mode, which reads far more of the
numbers and names and takes 8-10 minutes on four CPU cores:

```
uv run lineage-trace run /path/to/sheet.tif --run-id my-sheet-q --agent skip --checkpoints sqlite
```

## 6. Look at the result

The result is `work/runs/<run-id>/pipelines.gpkg`. Open it in QGIS on top of your image. It has five layers:

| Layer | What you see |
|---|---|
| `candidate_lines` | Every line the tracer found: pipelines, but also rivers, roads, borders and frames |
| `junction_pieces` | Short pieces inside junctions that belong to no line |
| `text` | A box around every label that was read, with its text |
| `pipelines` | The lines the agent decided are pipelines (empty until you run the agent) |
| `uncertain` | Lines the agent left out or doubted, with its reason, for you to review (empty until you run the agent) |

The lines should sit exactly on the drawn lines of your scan. If they are shifted, the georeferencing of the
image is off, not the tracing.

Next to the GeoPackage there are pictures for a first look without QGIS: `lines/preview_through_lines.png`,
`text/preview.png`, and `text/text.csv` with all labels as a table.

## 7. Run with the agent

The agent decides which of the traced lines are oil and gas pipelines, labels them and joins their pieces.

1. Set your key: `export ANTHROPIC_API_KEY=...`
2. The task prompt is `prompts/generic-prompt-graph-v2.md`. It is generic: the workflow fills it with what it
   measured on your sheet and writes the result to `work/runs/<run-id>/agent/prompt_task.md`. Read that file
   (it is written even with `--agent skip`) to see what the agent will be told.
3. Run, and tell the agent what you know about your sheet. Your `--instructions` reach the agent marked as your
   reading of the sheet: it follows them unless the map shows otherwise, and says so.

```
uv run lineage-trace run /path/to/sheet.tif --run-id my-sheet-q --checkpoints sqlite \
    --instructions "Solid red lines are gas pipelines, dashed red are proposed. Ignore everything else." \
    --extra /path/to/legend.png /path/to/company-index.txt
```

- `--instructions` is what the legend says, in your words. `--instructions @notes.txt` reads it from a file.
- `--extra` hands files to the agent as they are: a crop of the legend, a list of companies, notes.
- `--states FILE` and `--counties FILE` (optional): state borders and county lines for the map's time, lines or
  polygons (`.shp`, `.gpkg`, ...). Lines that follow them are marked (`on_state_border`, `on_county_line`), and the
  agent can draw them over the map. `--map-date 19240101` keeps only the records of a dated county file that are
  valid on that date.

With the same `--run-id` and `--checkpoints sqlite` as in step 5, a run that was interrupted picks up where it
stopped. The text stage, the slow part, is never repeated: every tile it has read is kept in the run folder.

What the agent did is in `work/runs/<run-id>/agent/`: `decisions.json` (the pipelines as lists of line ids),
`transcript.jsonl` (every step it took), and the prompts it was given.

## 8. Follow a run, stop it, continue it

From a second terminal:

```
uv run lineage-trace status my-sheet-q
```

It prints the stage the run is in, the node that is running, and how far it is (tiles read, agent steps).
The same information is in `work/runs/<run-id>/status.json`, rewritten as the run goes.

To stop a run, press Ctrl-C; it stops at once and nothing is lost. To continue it, give the same command again.
That needs `--checkpoints sqlite` on both runs. Without it the run starts from the top, but the tiles the text
stage has already read are kept, so it catches up quickly.

## 9. Settings

The defaults work. To change them, copy `trace.example.yaml` to `trace.yaml` and edit; the workflow reads
`trace.yaml` from the folder you run it in. The settings people change first:

| Setting | Why |
|---|---|
| `weights_dir` | The models are somewhere else |
| `work_dir` | The run folders should go somewhere else |
| `text.mode` | `fast` instead of `quality` |
| `text.doctr` | `off` if you did not download `doctr/` |
| `lines.state_borders` | A file of state borders used when a run has no `--states`, to mark lines that follow a border |
| `prep.enabled` | `false` to skip the prep steps (about a minute per sheet); the lines then have no ink colour or map face |
| `agent.model`, `agent.max_turns`, `agent.max_budget_usd`, `agent.effort` | Which model, how far it may go, and how much it thinks |

Suggested values for the agent:

```yaml
agent:
  model: claude-opus-5-5            # empty: the SDK's default model, which the run does not record
  max_budget_usd: 20                # the run stops when it has cost this much; empty: no limit
  effort: high                      # low | medium | high | xhigh | max; empty: the model's default
```

With these, the two agent runs of December 2026 cost $4.14 (1924 Kentucky sheet) and $5.25 (1953 US sheet). Name the model even if it is the default:
the run then records it in `agent/transcript.jsonl` and `result.json`.

Run the commands from the repository folder, so that `trace.yaml`, `weights/` and `prompts/` are found.

## 10. If something goes wrong

| Message | What to do |
|---|---|
| `no CRS / geotransform - the workflow needs a georeferenced image` | Georeference the image (step 4) |
| `8-bit RGB is needed` or `an RGB image is needed` | Export the image as 8-bit RGB |
| `OCR model file missing: ...` | Run `scripts/download_models.sh`, or set `--weights` (step 3) |
| `task prompt for the agent not found` | Run from the repository folder, or set `agent.prompt_file`. With `--agent skip` this is only a warning (`task prompt not built`): the run finishes without `agent/prompt_task.md` |
| `Not logged in` or `set ANTHROPIC_API_KEY` | Set the key (step 7), or use `--agent skip` |
| `JSON message exceeded maximum buffer size` | Raise `agent.max_message_mb` in `trace.yaml` (default 512) |
| The run ends with a Python error | `lineage-trace status <run-id>` shows which node failed and why. Fix that and give the same run command again |
| The process is killed while reading text | Out of memory: close other programs, and run one sheet at a time |

## What to expect

- **Time**, for a sheet of 25-50 megapixels on four CPU cores: lines 15-30 seconds, text 8-10 minutes in
  quality mode or 1-1.5 minutes in fast mode. The prep measurements add 30-100 seconds, building the prompt
  1-3 seconds. The agent comes on top and depends on the sheet and the prompt.
- **Lines**: the methods were tuned on scans where a drawn line is 3-6 pixels wide. Much coarser or much
  finer scans will trace worse.
- **Text**: about four of five numbers and town names are read. Place names are checked against a list of US
  places, so names on maps of other countries are read but not corrected.
- **The agent step has not yet been run against the Claude API** (as of 18 December 2026); everything before it
  has been run on four historical maps and checked against the research results. Expect to adjust the prompt
  after the first runs.

To check the installation itself: `uv sync --extra dev --extra sqlite`, then `uv run pytest`. The tests run the
whole workflow on a small made-up sheet in a few seconds and need neither models nor a key.
