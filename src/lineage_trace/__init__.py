"""lineage_trace: oil and gas pipelines from a georeferenced map image, as a stateful LangGraph workflow.

    image -> preprocessing (lines | text) -> text extraction -> line extraction -> agent -> pipelines.gpkg
"""
from .graph import build_graph, current_stage, start_input
from .settings import Settings
from .state import STAGES, TraceState
from .status import read_status

__all__ = ["Settings", "TraceState", "STAGES", "build_graph", "start_input", "current_stage", "read_status"]
__version__ = "0.1.0"
