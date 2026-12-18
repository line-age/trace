"""The agent that picks the oil and gas pipelines out of everything the tracer found.

  workspace.py   the folder the agent works in: line and label tables, overview pictures, the caller's extra files
  tools.py       what the agent can do: look at the map, query lines and labels, record pipelines
  decisions.py   the decision file (`decisions.json`): the contract between the agent and the result
  runner.py      runs the agent with the Claude Agent SDK
  contract.md    the fixed part of the instructions: workspace, tools, rules, decision format

The agent selects, labels and joins lines by id. It never produces geometry: every coordinate in the result comes
from the tracer."""
