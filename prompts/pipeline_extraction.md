<!-- PLACEHOLDER. This is the task prompt of the agent (settings: agent.prompt_file). Replace the text below with
     the real prompt; the workspace, the tools, the rules about geometry and the decision format are explained to
     the agent separately (src/lineage_trace/agent/contract.md) and need not be repeated here. -->

# Task

Find the oil and gas pipelines on this map.

1. Read the legend and any note on line symbols first (`view_map` with overlay `none`), and the files in `inputs/`.
   Work out which line symbols (colour, solid / dashed / dotted, thickness) stand for pipelines, and what they say
   about commodity and status.
2. Go through the sheet region by region. Record every line that is drawn with a pipeline symbol. Leave out
   rivers, roads, railways, political borders, the map frame, graticule and lettering.
3. Join the through-lines that are one pipeline.
4. Where numbers or names are printed along a line, put them in `label`. If the sheet has an index of companies,
   use it to fill `operator`.
5. Finish with a summary: which symbols you took as pipelines, how many pipelines per commodity, what is uncertain.
