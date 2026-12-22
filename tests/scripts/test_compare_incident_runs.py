"""compare_incident_runs.py: nodes matched by Mondo id across runs."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis" / "cloud"))
import compare_incident_runs as cr  # noqa: E402


def _run(d, i2c, aucs):
    d.mkdir()
    (d / "readout_dag.json").write_text(json.dumps({"int2cid": i2c, "name_by_id": {}}))
    pn = {str(k): {"auc_incident": a, "n_pos_incident": 30} for k, a in aucs.items()}
    (d / "p.json").write_text(json.dumps({"history_stacked": {"per_node": pn},
                                          "history_flat": {"per_node": pn}}))


def test_match_by_mondo_id(tmp_path, capsys):
    _run(tmp_path / "a", {"0": -1, "1": 100, "2": 200}, {1: 0.6, 2: 0.7})
    _run(tmp_path / "b", {"0": -1, "5": 200, "7": 100, "8": 300}, {5: 0.75, 7: 0.7, 8: 0.9})
    A = cr.by_cid(tmp_path / "a", "p.json", "history_stacked")
    B = cr.by_cid(tmp_path / "b", "p.json", "history_stacked")
    c = cr.compare(A, B)
    assert c["n"] == 2 and abs(c["B_minus_A_median"] - 0.075) < 1e-9 and c["B_wins"] == 2


def test_by_category_splits_genetic_from_other(tmp_path, capsys):
    _run(tmp_path / "a", {"1": 100, "2": 200, "3": 300}, {1: 0.6, 2: 0.7, 3: 0.5})
    _run(tmp_path / "b", {"1": 100, "2": 200, "3": 300}, {1: 0.7, 2: 0.6, 3: 0.6})
    tsv = tmp_path / "ribbon.tsv"
    tsv.write_text("# dismech_commit: x\nmondo_id\tdisorder_name\tcategory\n"
                   "MONDO:0000100\ta\tMendelian\nMONDO:0000300\tc\tGenetic\n"
                   "MONDO:0000200\tb\tComplex\n")
    cats = cr.load_categories(tsv)
    assert cats == {100: "Mendelian", 300: "Genetic", 200: "Complex"}
    groups = cr.category_groups(cats)
    assert groups["Mendelian or Genetic"] == {100, 300}
    assert groups["every other category"] == {200}
    assert cr.main(["x", tmp_path / "a", "p.json", tmp_path / "b", "p.json",
                    "--by-category", str(tsv)]) == 0
    out = capsys.readouterr().out
    assert "history_stacked · Mendelian or Genetic: 2 nodes" in out
    assert "B wins 2/2" in out
    assert "history_stacked · every other category: 1 nodes" in out
