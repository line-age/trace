import json

from lineage_trace.agent import decisions as D


def test_validate_drops_unknown_ids_and_double_claims():
    dec = dict(pipelines=[
        dict(line_ids=[0, 1, 99], commodity="gas", confidence=2),
        dict(pipeline_id="X", line_ids=[1, 2], commodity="steam", status="existing"),
        dict(line_ids=[]),
        "nonsense",
    ])
    clean, problems = D.validate(dec, n_lines=5, n_junction=0)
    assert [p["line_ids"] for p in clean["pipelines"]] == [[0, 1], [2]]
    assert clean["pipelines"][0]["confidence"] == 1.0
    assert clean["pipelines"][1]["commodity"] == "other" and clean["pipelines"][1]["pipeline_id"] == "X"
    assert len({p["pipeline_id"] for p in clean["pipelines"]}) == 2
    text = "\n".join(problems)
    assert "99 does not exist" in text and "line 1 already belongs" in text and "steam" in text and "not an object" in text


def test_validate_rejects_a_file_that_is_not_a_decision_file():
    clean, problems = D.validate([1, 2, 3], 5, 0)
    assert clean["pipelines"] == [] and problems


def test_store_writes_every_change_and_keeps_one_owner_per_line(tmp_path):
    s = D.DecisionStore(tmp_path / "decisions.json", n_lines=10, n_junction=3)
    ids, problems = s.set([dict(line_ids=[1, 2], commodity="oil"), dict(line_ids=[2, 3], junction_piece_ids=[0])])
    assert ids == ["P0001", "P0002"] and any("line 2 already belongs to P0001" in p for p in problems)
    on_disk = json.loads((tmp_path / "decisions.json").read_text())
    assert [p["line_ids"] for p in on_disk["pipelines"]] == [[1, 2], [3]]
    # replacing an entry by id may keep its own lines
    ids, problems = s.set([dict(pipeline_id="P0001", line_ids=[1, 2, 4], commodity="gas")])
    assert ids == ["P0001"] and not problems and s.owner()[4] == "P0001"
    assert s.remove(["P0002", "nope"]) == ["P0002"]
    s.finish("done")
    again = D.DecisionStore(tmp_path / "decisions.json", 10, 3)       # a later run finds what was decided
    assert [p["pipeline_id"] for p in again.data["pipelines"]] == ["P0001"] and again.data["summary"] == "done"
