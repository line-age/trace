"""Settings of the workflow: where the models and the working files are, and the few choices a caller makes.

Everything has a default; a YAML file (see `trace.example.yaml`) overrides it. Relative paths in the file are taken
from the folder of the file. Environment: TRACE_WORK (work folder), TRACE_WEIGHTS_DIR (models), TRACE_OCR_THREADS.
The parameters of the line and text methods themselves are defaults in their code (src/lineage_trace/lines, text)."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TextSettings:
    mode: str = "quality"          # quality: ~8-10 min per map on 4 CPU cores | fast: ~1-1.5 min, clearly weaker
    doctr: str = "auto"            # quality mode, extra docTR pass: auto (sheets with <= 36 tiles) | on | off
    strict: bool = False           # words only when they are gazetteer names / map words
    tile: int = 1024
    overlap: int = 128
    min_conf: float = 0.5          # readings below this confidence are dropped


@dataclass
class LineSettings:
    min_len_px: float = 15.0       # shortest centre-line piece kept
    lettering_boxes: str = "voted"         # text boxes used to remove lettering: voted (kept labels + anything two OCR
                                           # passes found; best on the labelled crops) | labels | all
    state_borders: Path | None = None      # file of modern state borders (polygons or lines): the default of a run's
                                           # states file (--states) -> attribute on_state_border
    border_buffer_deg: float = 0.02


@dataclass
class PrepSettings:
    enabled: bool = True           # the prompt kit's prep steps (ink, frame, colours, scales, tiles, map type) in
                                   # preprocess_lines: map face and ink colour per line, the ink table for the agent


@dataclass
class AgentSettings:
    mode: str = "claude"           # claude: Claude Agent SDK | skip: no agent, the result holds the candidates only
    model: str | None = None       # None: the SDK's default model
    prompt_file: Path = Path("prompts/generic-prompt-graph-v2.md")
    max_turns: int | None = 300
    max_budget_usd: float | None = None
    effort: str | None = None      # low | medium | high | xhigh | max
    allow_python: bool = False     # also give the agent a shell (Bash) inside its workspace
    join_max_gap_px: float = 40.0  # joined lines whose ends are closer than this are connected with a straight piece
    view_max_px: int = 1400        # longest side of a picture the agent is shown
    max_message_mb: int = 512      # largest single message read back from the agent process. The SDK's own default
                                   # is 1 MB, which one picture of a busy map region already exceeds


@dataclass
class OutputSettings:
    previews: bool = True          # PNG overviews next to the vectors
    include_candidates: bool = True        # all traced lines as layers of the result, for review


@dataclass
class Settings:
    work_dir: Path = Path("work")
    weights_dir: Path = Path("weights")
    text: TextSettings = field(default_factory=TextSettings)
    lines: LineSettings = field(default_factory=LineSettings)
    prep: PrepSettings = field(default_factory=PrepSettings)
    agent: AgentSettings = field(default_factory=AgentSettings)
    output: OutputSettings = field(default_factory=OutputSettings)

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, path: str | os.PathLike | None = None, **overrides: Any) -> "Settings":
        """settings from a YAML file (None: `trace.yaml` in the current folder if there is one, else defaults).
        `overrides` are dotted keys, e.g. Settings.load(None, **{"text.mode": "fast", "agent.mode": "skip"})."""
        if path is None and Path("trace.yaml").exists():
            path = "trace.yaml"
        raw = (yaml.safe_load(Path(path).read_text()) or {}) if path else {}
        base = Path(path).resolve().parent if path else Path.cwd()
        s = cls()
        for k, v in raw.items():
            _assign(s, k, v)
        for k, v in overrides.items():
            if v is not None:
                _assign(s, k, v)
        if os.environ.get("TRACE_WORK"):
            s.work_dir = Path(os.environ["TRACE_WORK"])
        if os.environ.get("TRACE_WEIGHTS_DIR"):
            s.weights_dir = Path(os.environ["TRACE_WEIGHTS_DIR"])
        s.work_dir = _abs(base, s.work_dir)
        s.weights_dir = _abs(base, s.weights_dir)
        s.agent.prompt_file = _abs(base, s.agent.prompt_file)
        s.lines.state_borders = _abs(base, s.lines.state_borders) if s.lines.state_borders else None
        s.validate()
        return s

    def validate(self) -> None:
        if self.text.mode not in ("quality", "fast"):
            raise ValueError(f"text.mode must be quality or fast, not {self.text.mode!r}")
        if self.text.doctr not in ("auto", "on", "off"):
            raise ValueError(f"text.doctr must be auto, on or off, not {self.text.doctr!r}")
        if self.lines.lettering_boxes not in ("voted", "labels", "all"):
            raise ValueError(f"lines.lettering_boxes must be voted, labels or all, not {self.lines.lettering_boxes!r}")
        if self.agent.mode not in ("claude", "skip"):
            raise ValueError(f"agent.mode must be claude or skip, not {self.agent.mode!r}")

    def as_dict(self) -> dict:
        return _plain(asdict(self))


def _assign(obj, key: str, value) -> None:
    head, _, rest = key.partition(".")
    names = {f.name: f for f in fields(obj)}
    if head not in names:
        raise KeyError(f"unknown setting {key!r}")
    cur = getattr(obj, head)
    if rest:
        _assign(cur, rest, value)
    elif hasattr(cur, "__dataclass_fields__"):
        if not isinstance(value, dict):
            raise TypeError(f"setting {key!r} needs a mapping")
        for k, v in value.items():
            _assign(cur, k, v)
    else:
        if isinstance(cur, Path) or "Path" in str(names[head].type):
            value = Path(value) if value is not None else None
        setattr(obj, head, value)


def _abs(base: Path, p) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, Path):
        return str(x)
    return x
