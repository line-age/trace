import numpy as np
import pytest

from lineage_trace.nodes.extract_lines import split_text_line
from lineage_trace.nodes.package_results import join
from lineage_trace.nodes.preprocess_lines import load_mask, save_mask
from lineage_trace.nodes.preprocess_text import pack, unpack
from lineage_trace.settings import Settings
from lineage_trace.state import _furthest


def test_join_chains_nearest_ends_and_respects_the_gap():
    a = np.array([[0, 0], [10, 0]])
    b = np.array([[30, 0], [12, 0]])            # reversed, 2 px from the end of a
    c = np.array([[200, 0], [260, 0]])          # far away
    chains, bridged = join([a, b, c], max_gap=40)
    assert len(chains) == 2 and bridged == pytest.approx(2.0)
    first = min(chains, key=lambda ch: ch[:, 0].min())
    assert first[0].tolist() in ([0, 0], [30, 0]) and len(first) == 4
    assert sorted([first[0, 0], first[-1, 0]]) == [0, 30]
    chains, bridged = join([a, c], max_gap=40)
    assert len(chains) == 2 and bridged == 0


def test_join_does_not_repeat_a_shared_end_point():
    chains, _ = join([np.array([[0, 0], [5, 5]]), np.array([[5, 5], [9, 9]])], 40)
    assert chains[0].tolist() == [[0, 0], [5, 5], [9, 9]]


def test_page_variants_are_stored_exactly():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 255, (64, 80, 3), dtype=np.uint8)
    few = rgb.copy()
    few[10:14, 5:60] = (240, 230, 200)                        # a few pixels painted out, like `dl`
    layer = np.full_like(rgb, 255)
    layer[20:30, 20:30] = 0                                     # a colour layer: nearly every pixel differs
    packed = pack(rgb, dict(dl=few, green=layer))
    assert "dl__mask" in packed and "green__full" in packed

    class Z(dict):
        files = property(lambda self: list(self))
    back = unpack(rgb, Z(packed))
    assert np.array_equal(back["dl"], few) and np.array_equal(back["green"], layer)


def test_ink_mask_round_trip(tmp_path):
    m = np.random.default_rng(1).random((37, 53)) > 0.7
    save_mask(tmp_path / "m.npz", m)
    assert np.array_equal(load_mask(tmp_path / "m.npz"), m)


def test_stage_reducer_keeps_the_later_stage():
    assert _furthest("", "loading_image") == "loading_image"
    assert _furthest("preprocessing", "loading_image") == "preprocessing"
    assert _furthest("extracting_text", "completed") == "completed"


def test_settings_file_and_overrides(tmp_path, monkeypatch):
    monkeypatch.delenv("TRACE_WORK", raising=False)
    monkeypatch.delenv("TRACE_WEIGHTS_DIR", raising=False)
    f = tmp_path / "trace.yaml"
    f.write_text("work_dir: w\ntext:\n  mode: fast\nlines:\n  state_borders: borders.shp\nagent:\n  max_turns: 7\n")
    s = Settings.load(f, **{"agent.mode": "skip", "text.doctr": None})
    assert s.work_dir == tmp_path / "w" and s.text.mode == "fast" and s.agent.mode == "skip" and s.agent.max_turns == 7
    assert s.lines.state_borders == tmp_path / "borders.shp" and s.text.doctr == "auto"
    with pytest.raises(ValueError):
        Settings.load(f, **{"text.mode": "slow"})
    with pytest.raises(KeyError):
        Settings.load(f, **{"text.nope": 1})


def test_join_leaves_a_t_junction_alone():
    trunk = np.array([[0, 0], [100, 0]])
    branch = np.array([[30, 0], [30, 50]])       # starts on the trunk, 30 px from its end
    chains, bridged = join([trunk, branch], max_gap=40)
    assert len(chains) == 2 and bridged == 0     # no shortcut from the branch to the end of the trunk
    stub = np.array([[130, 0], [104, 0]])        # continues the trunk across a 4 px gap
    chains, bridged = join([trunk, branch, stub], max_gap=40)
    assert len(chains) == 2 and bridged == pytest.approx(4.0)


def test_join_takes_a_branch_to_the_line_it_meets():
    trunk = np.array([[0, 0], [100, 0]])
    branch = np.array([[30, 6], [30, 50]])       # stops 6 px short of the trunk, 30 px from the trunk's end
    chains, bridged = join([trunk, branch], max_gap=40)
    assert len(chains) == 2 and bridged == pytest.approx(6.0)
    b = next(c for c in chains if len(c) == 3)
    assert b[0].tolist() == [30, 0] and b[1].tolist() == [30, 6]


def test_long_text_lines_are_cut_and_long_sparse_boxes_are_not():
    line_of_text = np.float32([[0, 0], [600, 0], [600, 20], [0, 20]])
    parts = split_text_line(line_of_text, n_char=45)                 # 30 letter heights long, 45 characters
    assert len(parts) == 4 and all(np.linalg.norm(p[1] - p[0]) <= 200 for p in parts)
    assert parts[0][0].tolist() == [0, 0] and parts[-1][1].tolist() == [600, 0] and parts[-1][2].tolist() == [600, 20]
    assert len(split_text_line(line_of_text, n_char=3)) == 1         # a pipeline mis-read as "l-1": left alone
    upright = np.float32([[0, 0], [20, 0], [20, 600], [0, 600]])     # the same box turned by 90 degrees
    parts = split_text_line(upright, n_char=45)
    assert len(parts) == 4 and all(abs(p[:, 1].max() - p[:, 1].min()) <= 200 for p in parts)
    short = np.float32([[0, 0], [150, 0], [150, 20], [0, 20]])
    assert len(split_text_line(short, 12)) == 1
