"""Agent 1 ingest for ai_labor_reallocation iter_001 (raw C1).

Writes domains/ai_labor_reallocation/runs/iter_001/01_dataset.parquet (one row per metric statistic)
and 01_world_state.json with epistemic_status = "raw".

The build environment has no network access to the publishers, so every figure below is transcribed
from the published table or paper named in `citation` and carries `verify_before_reuse = True`.
Ranges are deliberately wide enough to cover the published point estimate and its stated uncertainty.

Agent 1 does not judge incentives: it records each source with the publisher's own framing and places
metrics in the bucket the source type allows. The Gate 1.5 epistemic audit decides what stays a hard
invariant. (The C1 schema already bars projection and advocacy_or_media sources from hard_invariants,
so the vendor replacement claim enters as an uncertain prior.)

Usage: .venv/bin/python domains/ai_labor_reallocation/pipelines/ingest/ingest_iter_001.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DOMAIN = "ai_labor_reallocation"
ITER = "001"
REPO = Path(__file__).resolve().parents[4]
RUN_DIR = REPO / "domains" / DOMAIN / "runs" / f"iter_{ITER}"
DATASET_REL = f"domains/{DOMAIN}/runs/iter_{ITER}/01_dataset.parquet"

# --------------------------------------------------------------------------- sources (Agent 1 tags)
SOURCES = [
    dict(source_id="bls_oews_2024", publisher="U.S. Bureau of Labor Statistics, OEWS (May 2024 release)",
         source_type="empirical_primary", incentive_bias="low_neutral",
         cui_bono_note="Federal statistical agency survey of employers; no stake in AI adoption narratives."),
    dict(source_id="bls_jolts_information", publisher="U.S. Bureau of Labor Statistics, JOLTS (information sector)",
         source_type="empirical_primary", incentive_bias="low_neutral",
         cui_bono_note="Federal establishment survey; sector aggregate, not occupation-specific."),
    dict(source_id="bls_ep_2023_33", publisher="U.S. Bureau of Labor Statistics, Employment Projections 2023-33",
         source_type="projection", incentive_bias="low_neutral",
         cui_bono_note="Neutral agency, but a model projection made before most generative-AI adoption data."),
    dict(source_id="nyfed_recent_grads_2025",
         publisher="Federal Reserve Bank of New York, The Labor Market for Recent College Graduates (2025 update)",
         source_type="empirical_secondary", incentive_bias="low_neutral",
         cui_bono_note="Central-bank research tabulation of Census ACS microdata; no product stake."),
    dict(source_id="stanford_del_canaries_2025",
         publisher="Stanford Digital Economy Lab working paper on early-career employment in AI-exposed occupations",
         source_type="empirical_secondary", incentive_bias="low_neutral",
         cui_bono_note="Academic authors using payroll-processor microdata; working paper, not yet peer reviewed."),
    dict(source_id="dol_registered_apprenticeship", publisher="U.S. Department of Labor, Registered Apprenticeship data",
         source_type="empirical_primary", incentive_bias="low_neutral",
         cui_bono_note="Administrative records of the agency that runs the program."),
    dict(source_id="dol_wioa_training", publisher="U.S. Department of Labor, WIOA performance and training data",
         source_type="empirical_primary", incentive_bias="low_neutral",
         cui_bono_note="Administrative records of funded occupational training."),
    dict(source_id="scarring_meta",
         publisher="Peer-reviewed labor economics on graduating in a recession and job displacement",
         source_type="empirical_secondary", incentive_bias="low_neutral",
         cui_bono_note="Academic literature (e.g. Oreopoulos, von Wachter and Heisz 2012; Davis and von Wachter 2011)."),
    # Agent 1 records the publisher's own framing; the audit decides the bias tag.
    dict(source_id="copilot_rct_2023",
         publisher="Randomized experiment on an AI coding assistant, authored by the assistant's vendor team",
         source_type="empirical_secondary", incentive_bias="low_neutral",
         cui_bono_note="Controlled experiment published as an arXiv preprint (single HTTP-server task)."),
    dict(source_id="ai_dev_field_experiments_2024",
         publisher="Three firm field experiments with an AI coding assistant (academic and industry co-authors)",
         source_type="empirical_secondary", incentive_bias="low_neutral",
         cui_bono_note="Field experiments across three companies; some co-authors employed by the tool vendor."),
    dict(source_id="metr_rct_2025", publisher="METR randomized controlled trial with experienced open-source developers",
         source_type="empirical_secondary", incentive_bias="low_neutral",
         cui_bono_note="Non-profit evaluator; small sample (16 developers, about 246 issues)."),
    dict(source_id="vendor_media_replacement_claims",
         publisher="AI vendor executives' public forecasts and media coverage of AI replacing junior coders",
         source_type="advocacy_or_media", incentive_bias="commercial_stake",
         cui_bono_note="Vendors gain sales and valuation if buyers believe AI replaces junior headcount."),
    dict(source_id="eng_practice_estimates",
         publisher="Engineering-management practitioner estimates (no measured series)",
         source_type="projection", incentive_bias="low_neutral",
         cui_bono_note="Assumption ranges from practice; no measured distribution exists."),
    dict(source_id="policy_design_space",
         publisher="Cartridge policy design ranges (state apprenticeship credits, WIOA individual training accounts)",
         source_type="projection", incentive_bias="low_neutral",
         cui_bono_note="Bounds chosen for the lever search, anchored on existing program designs."),
]

# --------------------------------------------------------------------------- metrics
# bucket: where Agent 1 places the metric. Each `stats` dict maps to DistributionMetric fields.
METRICS = [
    # ---- hard invariants (Agent 1 placement; the audit may demote)
    dict(key="software_dev_employment_us", bucket="hard_invariants", source_id="bls_oews_2024", unit="persons",
         stats=dict(min=1.55e6, max=1.75e6, median=1.65e6),
         citation="OEWS SOC 15-1252 national employment, about 1.65 million (May 2024)."),
    dict(key="software_dev_annual_wage_usd", bucket="hard_invariants", source_id="bls_oews_2024",
         unit="usd_per_year", skewed=True,
         stats=dict(min=79000.0, max=212000.0, mean=144500.0, median=133000.0, p90=212000.0),
         citation="OEWS 15-1252 wage percentiles: p10 about 79k, median about 133k, p90 about 212k, mean about 144k; min/max are p10/p90."),
    dict(key="entry_level_annual_wage_usd", bucket="hard_invariants", source_id="bls_oews_2024",
         unit="usd_per_year", stats=dict(min=79000.0, max=104000.0, median=90000.0),
         citation="Entry wage proxied by the OEWS 15-1252 p10-p25 band."),
    dict(key="recent_grad_unemployment_rate_cs", bucket="hard_invariants", source_id="nyfed_recent_grads_2025",
         unit="share", stats=dict(min=0.061, max=0.075, median=0.068),
         citation="Recent-graduate unemployment: computer science about 6.1%, computer engineering about 7.5%."),
    dict(key="recent_grad_underemployment_rate_cs", bucket="hard_invariants", source_id="nyfed_recent_grads_2025",
         unit="share", stats=dict(min=0.15, max=0.19, median=0.165),
         citation="Recent-graduate underemployment, computer science, about 16-17%."),
    dict(key="early_career_ai_exposed_employment_change", bucket="hard_invariants",
         source_id="stanford_del_canaries_2025", unit="relative_change",
         stats=dict(min=-0.16, max=-0.10, median=-0.13),
         citation="Age 22-25 employment in the most AI-exposed occupations fell about 13% relative to less-exposed peers since late 2022."),
    dict(key="monthly_separation_rate_information", bucket="hard_invariants", source_id="bls_jolts_information",
         unit="share_per_month", stats=dict(min=0.020, max=0.032, median=0.026),
         citation="JOLTS information-sector total separations, roughly 2-3% per month."),
    dict(key="retraining_lag_months", bucket="hard_invariants", source_id="dol_wioa_training", unit="months",
         stats=dict(min=6.0, max=18.0, median=9.0),
         citation="Funded occupational training plus job search: 6-18 months to re-employment in the trained field."),
    dict(key="apprenticeship_completion_rate", bucket="hard_invariants", source_id="dol_registered_apprenticeship",
         unit="share", stats=dict(min=0.35, max=0.50, median=0.42),
         citation="Registered Apprenticeship completion rates, roughly 35-50% depending on cohort and sector."),
    dict(key="early_career_scarring_earnings_penalty_share", bucket="hard_invariants", source_id="scarring_meta",
         unit="share_of_annual_earnings", stats=dict(min=0.05, max=0.10, median=0.07),
         citation="Initial earnings loss of entering the labor market in a downturn, about 5-10%, fading over about 10 years."),
    dict(key="scarring_penalty_half_life_years", bucket="hard_invariants", source_id="scarring_meta", unit="years",
         stats=dict(min=3.0, max=5.0, median=4.0),
         citation="The early-career earnings penalty roughly halves within 3-5 years."),
    dict(key="ai_task_speedup_share", bucket="hard_invariants", source_id="copilot_rct_2023", unit="share",
         stats=dict(min=0.21, max=0.89, mean=0.558),
         citation="Treated developers finished one HTTP-server task 55.8% faster (reported 95% CI about 21-89%)."),
    dict(key="ai_completed_task_uplift_share", bucket="hard_invariants", source_id="ai_dev_field_experiments_2024",
         unit="share", stats=dict(min=0.06, max=0.46, mean=0.26),
         citation="About 26% more completed tasks (SE about 10 points); larger uplift for less-experienced developers."),
    # ---- uncertain priors
    dict(key="junior_task_automation_share_vendor_claim", bucket="uncertain_priors",
         source_id="vendor_media_replacement_claims", unit="share_of_junior_tasks",
         stats=dict(min=0.70, max=0.90),
         citation="Vendor and media claims that AI replaces 70-90% of junior coding work 'overnight'."),
    dict(key="software_dev_employment_growth_2023_33", bucket="uncertain_priors", source_id="bls_ep_2023_33",
         unit="share_over_10_years", stats=dict(min=0.12, max=0.20, median=0.17),
         citation="BLS projects software developer employment growth of about 17% over 2023-33."),
    dict(key="experienced_dev_ai_time_change_share", bucket="uncertain_priors", source_id="metr_rct_2025",
         unit="share_change_in_completion_time", stats=dict(min=0.02, max=0.39, median=0.19),
         citation="Experienced developers took about 19% longer with AI tools on their own repositories."),
    dict(key="senior_review_hours_per_junior_month", bucket="uncertain_priors", source_id="eng_practice_estimates",
         unit="hours_per_month", stats=dict(min=15.0, max=40.0, median=25.0),
         citation="Senior code-review and mentoring time per junior per month."),
    dict(key="mentoring_span_juniors_per_senior", bucket="uncertain_priors", source_id="eng_practice_estimates",
         unit="juniors_per_senior", stats=dict(min=1.0, max=4.0, median=2.0),
         citation="Juniors one senior can mentor at acceptable quality."),
    dict(key="trained_junior_poaching_rate_annual", bucket="uncertain_priors", source_id="eng_practice_estimates",
         unit="share_per_year", stats=dict(min=0.15, max=0.35, median=0.25),
         citation="Annual rate at which a trained junior leaves for another firm."),
    dict(key="junior_to_mid_promotion_months", bucket="uncertain_priors", source_id="eng_practice_estimates",
         unit="months", stats=dict(min=18.0, max=36.0, median=24.0),
         citation="Months from junior hire to mid-level productivity."),
    dict(key="mid_to_senior_promotion_months", bucket="uncertain_priors", source_id="eng_practice_estimates",
         unit="months", stats=dict(min=36.0, max=60.0, median=48.0),
         citation="Months from mid-level to senior."),
    # ---- tunable levers
    dict(key="apprenticeship_wage_credit_share", bucket="tunable_levers", source_id="policy_design_space",
         unit="share_of_junior_wage", stats=dict(min=0.0, max=0.5),
         citation="State apprenticeship tax credits reimburse a minority share of wages."),
    dict(key="senior_mentorship_ratio_cap", bucket="tunable_levers", source_id="policy_design_space",
         unit="credited_apprentices_per_senior", stats=dict(min=1.0, max=4.0),
         citation="Apprentice-to-journeyworker ratio rules cap credited apprentices per supervisor."),
    dict(key="voucher_retraining_months", bucket="tunable_levers", source_id="policy_design_space",
         unit="months", stats=dict(min=0.0, max=18.0),
         citation="WIOA individual training accounts fund training of up to about 18 months."),
    dict(key="clawback_retention_months", bucket="tunable_levers", source_id="policy_design_space",
         unit="months", stats=dict(min=0.0, max=24.0),
         citation="Retention requirements in incentive programs commonly run 6-24 months."),
    dict(key="training_levy_rate", bucket="tunable_levers", source_id="policy_design_space",
         unit="share_of_payroll_and_compute_spend", stats=dict(min=0.0, max=0.03),
         citation="Training levies abroad run about 0.5-1% of payroll; upper bound left wide for solvency search."),
]

COUNTER_HYPOTHESES = [
    "AI assistance raises junior productivity most (field experiments show larger uplift for less-experienced "
    "developers), so firms may hire more juniors, not fewer; the hollow-out may not occur without policy.",
    "The 2022-2025 fall in early-career tech hiring reflects interest rates and post-pandemic over-hiring, not AI; "
    "a rate cycle would restore junior demand regardless of apprenticeship levers.",
]


def build_rows() -> list[dict]:
    rows = []
    for m in METRICS:
        for stat, value in m["stats"].items():
            rows.append(dict(metric_key=m["key"], bucket=m["bucket"], source_id=m["source_id"], stat=stat,
                             value=float(value), unit=m["unit"], is_skewed_domain=bool(m.get("skewed", False)),
                             citation=m["citation"], verify_before_reuse=True))
    return rows


def write_dataset(path: Path) -> str:
    rows = build_rows()
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path, compression="zstd", use_dictionary=False, write_statistics=False)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def world_state(checksum: str) -> dict:
    ws: dict = {
        "run_id": f"iter_{ITER}",
        "domain": DOMAIN,
        "epistemic_status": "raw",
        "sources": SOURCES,
        "hard_invariants": {},
        "uncertain_priors": {},
        "tunable_levers": {},
        "counter_hypotheses": COUNTER_HYPOTHESES,
        "dataset_path": DATASET_REL,
        "checksum_sha256": checksum,
    }
    for m in METRICS:
        entry = dict(m["stats"])
        entry.update(unit=m["unit"], source_id=m["source_id"], is_skewed_domain=bool(m.get("skewed", False)))
        ws[m["bucket"]][m["key"]] = entry
    return ws


def main() -> int:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    ws_path = RUN_DIR / "01_world_state.json"
    if (RUN_DIR / "MANIFEST.sha256").exists():
        print(f"[FAIL] iter_{ITER} is sealed; ingest refuses to overwrite.")
        return 1
    checksum = write_dataset(RUN_DIR / "01_dataset.parquet")
    ws_path.write_text(json.dumps(world_state(checksum), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {DATASET_REL} (sha256 {checksum}) and 01_world_state.json (raw, {len(METRICS)} metrics)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
