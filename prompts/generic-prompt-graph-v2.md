<!--
The task prompt of the pipeline agent (setting agent.prompt_file). The build_prompt node fills it for each run
and writes the result to <run>/agent/prompt_task.md; this comment is not sent.

Version 2: generic-prompt-graph-v1.md (run on 1919 and 1924, 21 Dec 2026) and the reference lines of phase 3 (the
run's state and county files, the flag `on_county_line`, the overlay `support`, the kit's v2h5 rules about support
files and offsets). Without a state or county file the four placeholders of the reference lines are filled so that
the prompt is v1's, word for word (tests/test_prompt.py checks it). v1 was built from the prompt kit's
generic-prompt-v2h5.md (branch prompt-kit, commit 175005f), rewritten for this graph: the agent picks traced lines
by id instead of placing waypoints, and has no scripts. The workspace, the
tools, the geometry rules and the fields of a decision are in src/lineage_trace/agent/contract.md (the system
prompt) and are not repeated here.

Placeholders (src/lineage_trace/nodes/build_prompt.py): {LABEL} the map id; {PREP_SUMMARY} the prep summary;
{INSTRUCTIONS} what the person who started the run said about the sheet, and their files. The reference lines:
{REFERENCE_LINES} a section on the run's state and county files and what was found about them; {BOUNDARY_RULE} the
rule about lines near a boundary; {REFERENCE_CHECK} the check with the overlay `support`; {REFERENCE_SUMMARY} their
item in the finish summary (empty, or v1's text, without the files). The others name prep
files or prep columns, and are filled from the prep steps that finished, so the agent is never sent to a file or
a filter that is not there: {PREP_OUTPUTS} the table of prep folders; {OVERVIEW} the overview to start from;
{COLOUR_SOURCES} where the colours are described; {FIND_LINES} how to list candidates; {TILES} the tile windows;
{FACE_RULE} the rule about the map face; {LEFTOVER_QUERY} the query of the left-over check.

Keep it free of anything about one particular map: that comes in through the run's instructions. Once this
version has been run, change it by writing a new version next to it, not by editing it.
-->

# Find the pipelines on a historical map: {LABEL}

<task>
Find every pipeline printed on this scanned, georeferenced historical map and record each one from the traced
lines. List the lines you left out or doubt, for a person to review. The sheet has already been measured and
every drawn line has been traced: your work is reading the map, deciding what is a pipeline, choosing and
joining its lines, and checking the result.
</task>

## Measurements of the sheet

<prep_outputs>
{PREP_OUTPUTS}
</prep_outputs>

<prep_measurements>
{PREP_SUMMARY}
</prep_measurements>

## About this sheet

<caller_notes>
{INSTRUCTIONS}
</caller_notes>

{REFERENCE_LINES}## How to work

1. **Read the map.** Look at {OVERVIEW}, then read the title, legend,
   notes and labels with `view_map` (overlay `none`), zoomed in. Identify the map: title, date, author or
   publisher, area covered. Decide what a pipeline looks like from the legend; if the legend has no pipeline
   symbol, work it out from labels and context and give your evidence. List every line style and what it is,
   telling pipelines apart from boundaries, rivers, railroads, roads, graticule lines and the frame. Match each
   style to {COLOUR_SOURCES}. Then:
   - note the box of each panel that holds no pipelines (legend, title, notes, index, inset tables);
   - decide whether the pipeline colours print anything besides pipelines (boundaries, rivers, lettering, other
     symbols), and on what evidence.
2. **Find the pipeline lines.** List candidates with `find_lines`, {FIND_LINES} Go through the sheet tile by
   tile at full detail, never from a scaled-down view of the whole sheet: {TILES} `view_map` on a tile with
   overlay `lines` shows each line with its id. Look at every candidate before you record it.
3. **Record.** One pipeline per `set_pipelines` entry, with all its through-lines (`line_details` shows what
   touches each end); the number or name printed along it in `label`; the operator from the index, if the sheet
   has one. Record the lines you left out or doubt with `set_uncertain` (see the rules).
4. **Check and fix** (see "Check your work").
5. **Finish** with the summary described at the end.

Batch your calls. Every turn re-reads the whole conversation, so the number of turns, not the number of tool
calls, sets the cost of a run. Put calls that don't depend on each other in the same turn: look at the next 3-4
tiles together, ask for the details of many lines in one `line_details` call, record many pipelines in one
`set_pipelines` call. Each picture you look at stays in your context for the rest of the run.

<rules>
- The ink on the map decides what is there. Don't use outside knowledge about where pipelines ran.
- Where text or another feature covers a line, join the lines on either side only if the same line clearly
  continues on the other side. Blank paper means the line stops: don't join lines across a blank gap, unless the
  gap is part of the line's own dash pattern.
- Don't guess. Record anything uncertain with `set_uncertain` and a `reason`.
- A line is a pipeline only if the legend or a label says so:
  - a line style the legend doesn't list and no label explains (for example dashed or dotted, where the
    pipelines are solid) is not recorded as a pipeline;
  - where the legend has no pipeline symbol and you know the pipelines from labels, a line counts only where it
    is labelled as a pipeline or joins a labelled pipeline line. Other lines that look the same are not recorded
    as pipelines.

  Record each such line with `set_uncertain`, with a reason that ends in "for user review".
- Legend samples, index rules, panel borders and the frame are printed like lines but are not pipelines: don't
  record a line inside a panel, or {FACE_RULE}.
{BOUNDARY_RULE}
</rules>

## Check your work

Look at your result over the map with `view_map` (overlay `pipelines`), tile by tile at full detail. Look at
every place where you joined lines across a gap, lettering or a junction, each zoomed in to 100-200 px across:
at a lower zoom, a line that bends into a number or a letter looks like the pipeline. Remove or correct every
recorded line inside a panel or mostly outside the map face. Flag any pipeline that runs closely along a printed
boundary.{REFERENCE_CHECK}

If the pipeline colours print only pipelines, list the long lines of those colours that are in no pipeline and
no uncertain entry ({LEFTOVER_QUERY}). For each, decide: a
line you missed (record it), one you chose to leave out (`set_uncertain` with the reason), or not a pipeline
(say what it is). If the pipeline colours also print other things, skip this check and say why.

Fix the errors you find, and list each change in the summary with its reason.

## The finish summary

Call `finish` once, with a summary in Markdown that a reader can check, with pixel coordinates wherever it
points at the map:

1. **Map identification**: title, date, author or publisher, area covered, each with where on the sheet it was
   found.
2. **Summary**: what you found and your overall confidence, in a few sentences; how many pipelines and uncertain
   entries.
3. **Symbol table**: each line style, its appearance, its colour id, meaning, evidence and confidence; which
   lines you listed for user review and why.
4. **Panels**: the box of each panel you found.
5. **Pipelines**: notes only on those that need them.
6. **Check-and-fix pass**: what you changed and why; pipelines that run along a printed boundary; {REFERENCE_SUMMARY}the check of
   left-over pipeline colour: whether you made it (and if not, why), how many lines it listed and what each was.
7. **Not covered**: pipelines printed on the map that no traced line covers, with where they are; what you
   couldn't check.
