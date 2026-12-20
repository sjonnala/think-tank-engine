"""engine/reporting HTML helpers and engine/mechanisms protocol stubs."""
from __future__ import annotations

import pytest

from engine.mechanisms import ARCHETYPES, StackelbergMechanism
from engine.gates.registry import ARCHETYPES as REGISTRY_ARCHETYPES
from engine.reporting import BASE_CSS, PALETTE, embed_json, kpi_card, pill, render_page, svg_scatter, table


def test_page_escapes_text_and_cannot_close_script_tag():
    page = render_page("<b>title</b>", table(["a<"], [["<x>"]]), payload={"s": "</script><script>alert(1)"})
    assert "<b>title</b>" not in page and "&lt;b&gt;title&lt;/b&gt;" in page
    assert "&lt;x&gt;" in page and "</script><script>alert" not in page
    assert page.count("</script>") == 1  # only the payload tag's own closer
    for key, value in PALETTE.items():
        assert f"--{key}: {value};" in BASE_CSS
    assert embed_json({"a": "</b>"}) == '{\n  "a": "<\\/b>"\n}'


def test_helpers():
    assert 'class="pill pill-ok"' in pill("PASS", "ok")
    with pytest.raises(ValueError):
        pill("x", "purple")  # type: ignore[arg-type]
    assert "alert-red" in kpi_card("C3", "FAIL", "CLAIM-12", alert="red")
    svg = svg_scatter([{"label": "cf6", "j": 0.8, "k": 0.9}, {"label": "sq", "j": 0.82, "k": 0.95}], x="j", y="k")
    assert svg.count("<circle") == 2 and "cf6" in svg
    assert "no data" in svg_scatter([], x="j", y="k")


def test_mechanism_archetypes_match_registry_vocabulary():
    assert set(ARCHETYPES) == set(REGISTRY_ARCHETYPES)

    class Toy:
        def lever_names(self):
            return ["v"]

        def follower_response(self, levers, seed):
            return {"m": levers["v"] * seed}

        def planner_objective(self, metrics):
            return metrics["m"]

    assert isinstance(Toy(), StackelbergMechanism)
    assert not isinstance(object(), StackelbergMechanism)
