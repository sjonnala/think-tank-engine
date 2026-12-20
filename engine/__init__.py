"""Domain-agnostic core of the think-tank engine.

engine/contracts   C1-C4 Pydantic schemas (the law every artifact must satisfy)
engine/gates       lineage, claim gates, release-blocker / registry checks and the gatekeeper CLI
engine/solvers     reusable numeric helpers (bisection, paired CIs, Pareto frontiers)
engine/mechanisms  typed interfaces for mechanism archetypes (stubs only)
engine/geo         optional H3 GeoParquet layer builder and the spatial/CV ingest
engine/vision      optional calibrated CV asset extractor (no weight downloads)
engine/reporting   shared dark-mode HTML report shell

Domain-specific code and data live in domains/<slug>/ cartridges indexed by registry.yaml.
"""
