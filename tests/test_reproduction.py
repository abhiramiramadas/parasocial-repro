"""Check that the reanalysis reproduces the numbers printed in the paper.

Needs the OSF data in data/code_and_data (see README). Skips if it isn't there.
"""
import json
from pathlib import Path

import pytest

from repro import load
from repro.run_all import PAPER, study3, study6

pytestmark = pytest.mark.skipif(not load.DATA.exists(), reason="OSF data not downloaded")


def test_study3_means_match_paper():
    r = study3()["reproduction"]
    for cond, (pre, post) in PAPER["study3"].items():
        assert r[cond]["pre"] == pytest.approx(pre, abs=0.01)
        assert r[cond]["post"] == pytest.approx(post, abs=0.01)


def test_study3_sample_sizes_match_paper():
    r = study3()["reproduction"]
    assert {c: v["n"] for c, v in r.items()} == {
        "Doing nothing": 58, "Human": 46, "AI companion": 54, "AI posing as human": 32, "YouTube": 37}


def test_study3_comprehension_exclusion_removes_305():
    assert len(load.study3(comprehension=False)) - len(load.study3()) > 0
    import pandas as pd
    d = pd.read_csv(load.DATA / "e2_loneliness/data/data.csv", sep=";", dtype=str)
    d = d[d.Finished == "1"]
    d = d[(d.att_1 == "2") & (d.att_2 == "2")]
    d = d[~(pd.to_numeric(d["Duration..in.seconds."]) < 900)].drop_duplicates("workerId")
    assert len(d) == 601
    assert int((~((d.comp_2 == "1") & (d.comp_1 == "2"))).sum()) == 305


def test_study6_matches_paper():
    r = study6()["reproduction"]
    assert r["mean_x"] == pytest.approx(PAPER["study6"]["AI companion"], abs=0.01)
    assert r["mean_y"] == pytest.approx(PAPER["study6"]["Control bot"], abs=0.01)


def test_saved_results_match_paper():
    path = Path(__file__).resolve().parents[1] / "results" / "results.json"
    r = json.loads(path.read_text())
    assert r["study4"]["reproduction"]["pre"] == pytest.approx(PAPER["study4"]["before"], abs=0.01)
    assert r["study4"]["reproduction"]["t"] == pytest.approx(PAPER["study4"]["t"], abs=0.01)
    for k in ("heard_vs_assistant", "heard_vs_control"):
        assert r["study5"]["mediation"][k]["indirect"] == pytest.approx(PAPER["study5"][k], abs=0.01)
