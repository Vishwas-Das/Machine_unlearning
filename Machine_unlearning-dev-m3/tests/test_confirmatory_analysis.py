import json

import numpy as np
import pytest
from scipy import stats

from unlearnbench.confirmatory_analysis import analyse, cp_one_sided, mcnemar_exact, to_markdown
from unlearnbench.controlled import controlled_config_from_dict, run_controlled
from test_m3_integration import RAW


def test_cp_one_sided_bounds():
    assert cp_one_sided(0, 300, 0.01, "upper") == pytest.approx(1 - 0.01 ** (1 / 300))
    assert cp_one_sided(0, 300, 0.01, "lower") == 0.0
    assert cp_one_sided(300, 300, 0.01, "upper") == 1.0
    lo = cp_one_sided(150, 300, 0.01, "lower")
    assert stats.binom.sf(149, 300, lo) == pytest.approx(0.01, rel=1e-6)


def test_mcnemar_exact():
    a = np.array([1, 1, 1, 1, 0, 0, 1, 0], bool)
    b = np.array([0, 0, 0, 1, 0, 1, 1, 0], bool)
    m = mcnemar_exact(a, b)
    assert (m["a_only"], m["b_only"]) == (3, 1)
    assert m["p_value"] == pytest.approx(stats.binomtest(3, 4, 0.5).pvalue)
    assert mcnemar_exact(a, a)["p_value"] == 1.0


@pytest.fixture(scope="module")
def fake_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("conf")
    raw = {**RAW, "audit": {**RAW["audit"], "reference_calibrated_family": True}}
    for i, name in enumerate(("c1_main", "c2_forget20", "c3_weighted_strat", "c3_weighted_unstrat")):
        r = {**raw, "base_seed": 3910}  # same seeds for the c3 pair, as in the real design
        if name == "c3_weighted_unstrat":
            r["audit"] = {**raw["audit"], "stratify_by_class": False}
        run_controlled(controlled_config_from_dict(r), root / name, single_thread=True)
    return root


def test_analyse_produces_all_claims_and_secondary(fake_root, tmp_path):
    res = analyse(fake_root)
    assert res["missing_experiments"] == []
    assert set(res["claims"]) == {"CH1_c1_primary_valid", "CH2_c1_primary_detects_original",
                                  "CH3_c2_primary_detects_original",
                                  "CH4_c3_primary_valid_under_class_shift", "CH5_c1_rc_valid"}
    for c in res["claims"].values():
        assert isinstance(c["met"], bool) and c["n"] == 2
    assert "S4_c1_rc_vs_primary_on_original" in res["secondary"]
    assert "S5_c3_unstratified_vs_stratified_false_rate" in res["secondary"]
    md = to_markdown(res)
    assert "CH1_c1_primary_valid" in md and "Secondary" in md
    json.dumps(res)  # serialisable


def test_analyse_reports_missing_experiments(tmp_path):
    res = analyse(tmp_path)
    assert set(res["missing_experiments"]) == {"c1_main", "c2_forget20", "c3_weighted_strat",
                                               "c3_weighted_unstrat"}
    assert res["claims"] == {}
