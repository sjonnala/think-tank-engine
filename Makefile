PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
DOMAIN ?= elder_care_raas
ITER ?= 001
VALIDATE = $(PYTHON) engine/gates/validate.py --domain $(DOMAIN)
FORCE ?=
STRICT ?=
SLUG ?=
ARCHETYPE ?= stackelberg_abm

.PHONY: help setup test status new-iter next-iter \
        validate-c1 validate-c1-audited validate-c2 validate-c3 validate-c4 validate-all \
        seal verify-seal telemetry new-domain validate-registry list-domains

help:
	@echo "Think Tank Engine gatekeeper (DOMAIN defaults to elder_care_raas; ITER may be 005, 001..005 or 001,003)"
	@echo "  make setup                              create .venv and install requirements"
	@echo "  make test                               run contract, lineage, engine and sim tests"
	@echo "  make list-domains                       cartridges in registry.yaml"
	@echo "  make validate-registry                  every registry entry has a valid domain.yaml + release_blockers.yaml"
	@echo "  make new-domain SLUG=<slug> [ARCHETYPE=stackelberg_abm|matching|shapley|network_flow]"
	@echo "  make status [DOMAIN=x] [ITER=XXX]       stage status and next action (all iterations if ITER unset on cmd line)"
	@echo "  make next-iter [DOMAIN=x] [FORCE=1]     create the next iteration (previous must be sealed)"
	@echo "  make new-iter DOMAIN=x ITER=XXX         create a specific iteration (refuses to overwrite)"
	@echo "  make validate-c1 DOMAIN=x ITER=XXX      raw world state: schema + checksum"
	@echo "  make validate-c1-audited ...            also requires epistemic_status == audited"
	@echo "  make validate-c2|c3|c4 ...              schema + lineage against upstream artifacts (c3 enforces claim gates; STRICT=1 ignores audit note)"
	@echo "  make validate-all DOMAIN=x ITER=XXX     all four gates (each iteration stops at its first failing gate)"
	@echo "  make seal DOMAIN=x ITER=XXX             freeze a completed iteration (writes MANIFEST.sha256; blocks on Release blocker / unverified claims)"
	@echo "  make verify-seal DOMAIN=x ITER=XXX      detect edits or claim-gate failures (STRICT=1 ignores audit note)"
	@echo "  make telemetry                          run the local MCP telemetry server (stdio)"

setup:
	test -x .venv/bin/python || python3 -m venv .venv
	.venv/bin/pip install -q -r requirements.txt

test:
	$(PYTHON) -m pytest -q tests

status:
ifeq ($(origin ITER),command line)
	@$(VALIDATE) status $(ITER)
else
	@$(VALIDATE) status
endif

new-iter:
	@$(VALIDATE) new-iter $(ITER)

next-iter:
	@$(VALIDATE) next-iter $(if $(FORCE),--force,)

# Raw world state (after Agent 1): schema + checksum only.
validate-c1:
	$(VALIDATE) c1 $(ITER)

# After Gate 1.5: also requires epistemic_status == "audited".
validate-c1-audited:
	$(VALIDATE) c1 $(ITER) --require-audited

validate-c2:
	$(VALIDATE) c2 $(ITER)

validate-c3:
	$(VALIDATE) c3 $(ITER) $(if $(STRICT),--strict,)

validate-c4:
	$(VALIDATE) c4 $(ITER)

# C1 (audited) -> C2 -> C3 -> C4 for each iteration in ITER, stopping an iteration at its first failure.
validate-all:
	$(VALIDATE) all $(ITER) $(if $(STRICT),--strict,)

seal:
	$(VALIDATE) seal $(ITER)

verify-seal:
	$(VALIDATE) verify-seal $(ITER) $(if $(STRICT),--strict,)

new-domain:
	@test -n "$(SLUG)" || (echo "usage: make new-domain SLUG=<slug> [ARCHETYPE=...]" && exit 1)
	$(PYTHON) engine/gates/validate.py new-domain $(SLUG) --archetype $(ARCHETYPE)

validate-registry:
	$(PYTHON) engine/gates/validate.py validate-registry

list-domains:
	@$(PYTHON) engine/gates/validate.py list-domains

telemetry:
	$(PYTHON) mcp/telemetry_server.py
