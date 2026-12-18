"""Ink centre-line tracing for scanned line maps: the final line method of the research phase (`ink_centerline`,
lineage-tracing-models/pipeline_1_lines/ink_centerline, code unchanged). No neural network, no weights.

    mask, scale, max_width = ink_mask(rgb, valid, scale, screens)                       # preprocessing
    t = trace_from_mask(rgb, mask, scale, max_width, text_polys, screens)               # extraction
    t = trace(rgb, text_polys, valid, scale, screens)                                   # both in one call

`t` is a dict: mask, sk (skeleton), strokes (through-lines), remnants (junction pieces), scale, w0.
"""
from .centerline import skeleton_polylines_cc
from .inkmask import has_screens, line_scale
from .throughlines import ink_mask, trace, trace_from_mask

__all__ = ["has_screens", "line_scale", "ink_mask", "trace", "trace_from_mask", "skeleton_polylines_cc"]
