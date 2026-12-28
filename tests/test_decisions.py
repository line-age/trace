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


def test_uncertain_lines_are_never_also_in_a_pipeline(tmp_path):
    s = D.DecisionStore(tmp_path / "decisions.json", n_lines=10, n_junction=0)
    s.set([dict(line_ids=[1, 2], commodity="gas")])
    ids, problems = s.set_uncertain([dict(line_ids=[2, 3, 4], reason="dashed, not in the legend"),
                                     dict(line_ids=[5], reason=""), dict(line_ids=[4], reason="again")])
    assert ids == ["U0001"] and s.uncertain_owner() == {3: "U0001", 4: "U0001"}
    text = "\n".join(problems)
    assert "line 2 belongs to pipeline P0001" in text and "no reason" in text and "line 4 is already in U0001" in text
    # recording an uncertain line in a pipeline takes it out of its uncertain entry; an emptied entry goes
    ids, problems = s.set([dict(pipeline_id="P0001", line_ids=[1, 2, 3, 4])])
    assert s.data["uncertain"] == [] and any("moved from U0001 to P0001" in p and "is empty" in p for p in problems)
    assert s.set_uncertain([dict(line_ids=[6], reason="r", label="12")])[0] == ["U0002"]   # U0001 is not given again
    assert s.remove_uncertain(["U0001", "nope"]) == [] and s.remove_uncertain(["U0002"]) == ["U0002"]
    assert s.data["uncertain"] == []


def test_validate_keeps_pipelines_first_and_reads_files_without_uncertain():
    clean, problems = D.validate(dict(pipelines=[dict(line_ids=[1])],
                                      uncertain=[dict(line_ids=[1, 2], reason="r"), dict(line_ids=[2], reason="r")]), 5, 0)
    assert [u["line_ids"] for u in clean["uncertain"]] == [[2]]
    assert any("line 1 belongs to pipeline" in p for p in problems) and any("dropped" in p for p in problems)
    clean, problems = D.validate(dict(pipelines=[dict(line_ids=[1])]), 5, 0)      # written before `uncertain` existed
    assert clean["uncertain"] == [] and not problems


def test_an_id_is_never_given_twice(tmp_path):
    s = D.DecisionStore(tmp_path / "decisions.json", n_lines=10, n_junction=0)
    s.set_uncertain([dict(line_ids=[1], reason="a"), dict(line_ids=[2], reason="b")])
    s.set([dict(line_ids=[2])])                                   # empties U0002, which goes
    ids, _ = s.set_uncertain([dict(line_ids=[5], reason="c")])
    assert ids == ["U0003"]                                       # not U0002 again
    assert s.remove_uncertain(["U0002"]) == [] and [u["uncertain_id"] for u in s.data["uncertain"]] == ["U0001", "U0003"]
    s.set([dict(line_ids=[6]), dict(line_ids=[7])])               # P0002, P0003
    s.remove(["P0003"])
    ids, _ = s.set([dict(line_ids=[8])])
    assert ids == ["P0004"]
    ids, _ = s.set([dict(pipeline_id="P0009", line_ids=[9])])     # an id the agent chose counts too
    assert s.set([dict(line_ids=[3])])[0] == ["P0010"]
    # the counters are in the file: a later run goes on from there
    again = D.DecisionStore(tmp_path / "decisions.json", 10, 0)
    assert again.data["last_ids"] == {"P": 10, "U": 3}
    assert again.set_uncertain([dict(line_ids=[0], reason="d")])[0] == ["U0004"]


def test_validate_gives_new_ids_above_every_id_in_the_file():
    clean, _ = D.validate(dict(pipelines=[dict(line_ids=[0]), dict(pipeline_id="P0001", line_ids=[1])]), 5, 0)
    assert [p["pipeline_id"] for p in clean["pipelines"]] == ["P0002", "P0001"]
    clean, _ = D.validate(dict(pipelines=[dict(line_ids=[0])], last_ids=dict(P=7, U="x")), 5, 0)
    assert clean["pipelines"][0]["pipeline_id"] == "P0008" and clean["last_ids"] == {"P": 8, "U": 0}
