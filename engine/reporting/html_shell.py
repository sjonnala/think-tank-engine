"""Dark-mode, single-file HTML report shell.

The palette, base CSS, KPI cards, status pills, chart panel and tooltip are the shared parts of
domains/elder_care_raas/pipelines/analysis/audit_duet_pr.py and audit_iter_006.py, which keep their
own inline templates unchanged so the reports they generated stay reproducible. New reports should
build on these helpers instead of copying a template.

Everything is static: no external fonts, scripts or CDNs. Text is HTML-escaped; JSON payloads are
embedded with `</` escaped so a string can never close the <script> tag.
"""
from __future__ import annotations

import html
import json
from typing import Any, Iterable, Literal, Mapping, Sequence

PALETTE: dict[str, str] = {
    "bg": "#0b1020",
    "surface": "#121931",
    "surface-2": "#182240",
    "border": "#26335c",
    "text": "#e6ecff",
    "muted": "#98a6cc",
    "accent": "#60a5fa",
    "cyan": "#22d3ee",
    "green": "#34d399",
    "amber": "#fbbf24",
    "red": "#f87171",
    "purple": "#c084fc",
}

Tone = Literal["ok", "fail", "warn", "info", "cyan"]
_TONE_COLOR = {"ok": "green", "fail": "red", "warn": "amber", "info": "accent", "cyan": "cyan"}


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _pill_css() -> str:
    rows = []
    for tone, key in _TONE_COLOR.items():
        c = PALETTE[key]
        rows.append(
            f"  .pill-{tone} {{ background: {_rgba(c, 0.14)}; color: var(--{key}); border-color: {_rgba(c, 0.35)}; }}"
        )
    return "\n".join(rows)


BASE_CSS = (
    "  :root {\n"
    + "".join(f"    --{k}: {v};\n" for k, v in PALETTE.items())
    + """  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
         line-height: 1.5; font-size: 14px; }
  .container { max-width: 1400px; margin: 0 auto; padding: 24px 24px 64px; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 16px;
           border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 22px; }
  h1 { margin: 0 0 6px; font-size: 22px; font-weight: 700; letter-spacing: -0.02em; }
  h2 { margin: 28px 0 12px; font-size: 17px; font-weight: 650; }
  .subtitle { color: var(--muted); font-size: 13px; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 12px; }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin-bottom: 20px; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }
  .card.alert-red { border-color: rgba(248,113,113,0.55); background: linear-gradient(180deg, rgba(248,113,113,0.09), var(--surface)); }
  .card.alert-amber { border-color: rgba(251,191,36,0.5); background: linear-gradient(180deg, rgba(251,191,36,0.08), var(--surface)); }
  .kpi-label { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 4px; }
  .kpi-value { font-size: 18px; font-weight: 700; margin-bottom: 4px; }
  .kpi-sub { color: var(--muted); font-size: 12px; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600;
          border: 1px solid transparent; white-space: nowrap; }
"""
    + _pill_css()
    + """
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em;
       background: var(--surface-2); position: sticky; top: 0; }
  .chart-panel { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 14px; }
  .chart-tooltip { position: fixed; pointer-events: none; background: var(--surface-2); border: 1px solid var(--border);
                   border-radius: 8px; padding: 8px 10px; font-size: 12px; display: none; z-index: 10; }
"""
)


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def pill(text: str, tone: Tone = "info") -> str:
    if tone not in _TONE_COLOR:
        raise ValueError(f"unknown tone '{tone}'")
    return f'<span class="pill pill-{tone}">{esc(text)}</span>'


def kpi_card(label: str, value: str, sub: str = "", alert: Literal["", "red", "amber"] = "") -> str:
    cls = f"card alert-{alert}" if alert else "card"
    sub_html = f'<div class="kpi-sub">{esc(sub)}</div>' if sub else ""
    return (f'<div class="{cls}"><div class="kpi-label">{esc(label)}</div>'
            f'<div class="kpi-value">{esc(value)}</div>{sub_html}</div>')


def table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def embed_json(payload: Any) -> str:
    """JSON safe to place inside <script type="application/json">."""
    return json.dumps(payload, indent=2, allow_nan=False).replace("</", "<\\/")


def svg_scatter(
    points: Sequence[Mapping[str, Any]],
    *,
    x: str,
    y: str,
    label: str = "label",
    width: int = 960,
    height: int = 360,
    pad: int = 48,
    color: str = "accent",
) -> str:
    """Static inline SVG scatter of `points` (mappings with numeric `x` and `y` keys)."""
    if not points:
        return f'<svg viewBox="0 0 {width} {height}" role="img"><text x="{pad}" y="{pad}" fill="{PALETTE["muted"]}">no data</text></svg>'
    xs = [float(p[x]) for p in points]
    ys = [float(p[y]) for p in points]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    sx = (width - 2 * pad) / ((x1 - x0) or 1.0)
    sy = (height - 2 * pad) / ((y1 - y0) or 1.0)
    fill = PALETTE.get(color, PALETTE["accent"])
    dots = []
    for p, xv, yv in zip(points, xs, ys):
        cx = pad + (xv - x0) * sx
        cy = height - pad - (yv - y0) * sy
        dots.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{fill}" fill-opacity="0.88" '
            f'stroke="{PALETTE["bg"]}" stroke-width="1.5"><title>{esc(p.get(label, ""))} '
            f'({esc(x)}={xv:g}, {esc(y)}={yv:g})</title></circle>'
        )
    axis = PALETTE["border"]
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" style="width:100%;height:auto;display:block">'
        f'<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="{axis}"/>'
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="{axis}"/>'
        f'<text x="{width - pad}" y="{height - pad + 32}" fill="{PALETTE["muted"]}" text-anchor="end" font-size="12">{esc(x)}</text>'
        f'<text x="{pad - 8}" y="{pad - 12}" fill="{PALETTE["muted"]}" font-size="12">{esc(y)}</text>'
        + "".join(dots)
        + "</svg>"
    )


def render_page(
    title: str,
    body_html: str,
    *,
    subtitle: str = "",
    payload: Any = None,
    extra_css: str = "",
    script: str = "",
) -> str:
    """A complete single-file HTML document. `body_html` and `script` are trusted HTML/JS you built
    with the helpers above; `payload` (if given) is embedded as JSON in #payload."""
    data = (f'<script id="payload" type="application/json">{embed_json(payload)}</script>\n'
            if payload is not None else "")
    js = f"<script>\n{script}\n</script>\n" if script else ""
    sub = f'<div class="subtitle">{esc(subtitle)}</div>' if subtitle else ""
    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\" />\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />\n"
        f"<title>{esc(title)}</title>\n<style>\n{BASE_CSS}{extra_css}\n</style>\n</head>\n<body>\n"
        f"<div class=\"container\">\n<header><div><h1>{esc(title)}</h1>{sub}</div></header>\n"
        f"{body_html}\n</div>\n<div class=\"chart-tooltip\" id=\"chart-tooltip\"></div>\n{data}{js}</body>\n</html>\n"
    )
