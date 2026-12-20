"""Shared dark-mode HTML report helpers (extracted from the elder_care_raas audit report generators)."""
from engine.reporting.html_shell import (
    BASE_CSS,
    PALETTE,
    embed_json,
    kpi_card,
    pill,
    render_page,
    svg_scatter,
    table,
)

__all__ = ["BASE_CSS", "PALETTE", "embed_json", "kpi_card", "pill", "render_page", "svg_scatter", "table"]
