"""Schema-level tests for the C1-C4 contracts."""
from __future__ import annotations

import copy

import pytest
from pydantic import ValidationError

from c1_world_state import WorldStateContract
from c2_mechanism_spec import MechanismSpecContract
from c3_sim_results import SimResultsContract
from c4_redteam_audit import RedTeamAuditContract
from conftest import audit, results, spec, world_state


def test_valid_payloads():
    WorldStateContract.model_validate(world_state())
    MechanismSpecContract.model_validate(spec())
    SimResultsContract.model_validate(results())
    RedTeamAuditContract.model_validate(audit())


# ---- C1: epistemic hygiene
def test_projection_cannot_be_hard_invariant():
    ws = world_state(status="raw")
    ws["hard_invariants"]["tam"] = {"min": 1, "max": 2, "source_id": "vendor"}
    with pytest.raises(ValidationError, match="Move it to uncertain_priors"):
        WorldStateContract.model_validate(ws)


def test_audited_invariant_needs_neutral_source():
    ws = world_state()
    ws["sources"].append({"source_id": "lobby", "publisher": "Trade group", "source_type": "empirical_secondary",
                          "incentive_bias": "political_advocacy", "cui_bono_note": "Members gain."})
    ws["hard_invariants"]["x"] = {"min": 0, "max": 1, "source_id": "lobby"}
    with pytest.raises(ValidationError, match="biased source"):
        WorldStateContract.model_validate(ws)


def test_skewed_mean_requires_median_and_p90():
    ws = world_state()
    del ws["hard_invariants"]["income_usd"]["p90"]
    with pytest.raises(ValidationError, match="median' and 'p90"):
        WorldStateContract.model_validate(ws)


def test_audited_needs_two_counter_hypotheses():
    ws = world_state()
    ws["counter_hypotheses"] = ["only one"]
    with pytest.raises(ValidationError, match="at least 2"):
        WorldStateContract.model_validate(ws)
    ws["epistemic_status"] = "raw"
    WorldStateContract.model_validate(ws)  # raw drafts may have one


def test_key_in_one_bucket_only():
    ws = world_state()
    ws["tunable_levers"]["income_usd"] = copy.deepcopy(ws["hard_invariants"]["income_usd"])
    with pytest.raises(ValidationError, match="appears in both"):
        WorldStateContract.model_validate(ws)


def test_unknown_source_and_inverted_bounds():
    ws = world_state()
    ws["uncertain_priors"]["subscription_usd"]["source_id"] = "nope"
    with pytest.raises(ValidationError, match="unknown source_id"):
        WorldStateContract.model_validate(ws)
    ws = world_state()
    ws["tunable_levers"]["voucher_usd"]["min"] = 900
    with pytest.raises(ValidationError, match="cannot exceed"):
        WorldStateContract.model_validate(ws)


# ---- C2
def test_weights_must_sum_to_one():
    s = spec()
    s["planner_objectives"][0]["weight"] = 0.5
    with pytest.raises(ValidationError, match="sum to 1.0"):
        MechanismSpecContract.model_validate(s)


@pytest.mark.parametrize("mutate,msg", [
    (lambda s: s["sweep_grid"].update(seeds=[1, 1]), "unique"),
    (lambda s: s["agent_classes"].append(dict(s["agent_classes"][0])), "agent_classes names"),
    (lambda s: s["lever_grid"].update(voucher_usd=[]), "empty"),
    (lambda s: s.update(extra_key=1), "Extra inputs"),
])
def test_spec_rejections(mutate, msg):
    s = spec()
    mutate(s)
    with pytest.raises(ValidationError, match=msg):
        MechanismSpecContract.model_validate(s)


def test_grid_size():
    assert MechanismSpecContract.model_validate(spec()).grid_size() == 6


# ---- C3
def test_failed_invariants_need_anomalies():
    r = results()
    r["invariants_passed"] = False
    with pytest.raises(ValidationError, match="no anomalies"):
        SimResultsContract.model_validate(r)


def test_p90_keys_subset_and_unique_policies():
    r = results()
    r["pareto_frontier"][0]["metrics_p90"] = {"other": 1.0}
    with pytest.raises(ValidationError, match="not in metrics"):
        SimResultsContract.model_validate(r)
    r = results()
    r["pareto_frontier"].append(copy.deepcopy(r["pareto_frontier"][0]))
    with pytest.raises(ValidationError, match="unique"):
        SimResultsContract.model_validate(r)


# ---- C4
def test_shock_must_be_parameterized():
    a = audit()
    a["next_iter_shocks"].append({"parameter": "vague"})
    with pytest.raises(ValidationError, match="must set"):
        RedTeamAuditContract.model_validate(a)


def test_shock_parameters_unique():
    a = audit()
    a["next_iter_shocks"].append({"parameter": "audit_rate", "value": 0.1})
    with pytest.raises(ValidationError, match="unique"):
        RedTeamAuditContract.model_validate(a)
