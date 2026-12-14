PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
ITER ?= 001
VALIDATE = $(PYTHON) contracts/validate.py
FORCE ?=
STRICT ?=

.PHONY: help setup test status new-iter next-iter \
        validate-c1 validate-c1-audited validate-c2 validate-c3 validate-c4 validate-all \
        seal verify-seal telemetry

help:
	@echo "Think Tank Engine gatekeeper"
	@echo "  make setup                    create .venv and install requirements"
	@echo "  make test                     run contract + lineage tests"
	@echo "  make status [ITER=XXX]        stage status and next action (all iterations if ITER unset on cmd line)"
	@echo "  make next-iter [FORCE=1]      create the next iteration (previous must be sealed)"
	@echo "  make new-iter ITER=XXX        create a specific iteration (refuses to overwrite)"
	@echo "  make validate-c1 ITER=XXX     raw world state: schema + checksum"
	@echo "  make validate-c1-audited ...  also requires epistemic_status == audited"
	@echo "  make validate-c2|c3|c4 ...    schema + lineage against upstream artifacts (c3 enforces claim gates; STRICT=1 ignores audit note)"
	@echo "  make validate-all ITER=XXX    all four gates"
	@echo "  make seal ITER=XXX            freeze a completed iteration (writes MANIFEST.sha256; blocks on Release blocker / unverified claims)"
	@echo "  make verify-seal ITER=XXX     detect edits or claim-gate failures (STRICT=1 ignores audit note)"
	@echo "  make telemetry                run the local MCP telemetry server (stdio)"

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

validate-all: validate-c1-audited validate-c2 validate-c3 validate-c4

seal:
	$(VALIDATE) seal $(ITER)

verify-seal:
	$(VALIDATE) verify-seal $(ITER) $(if $(STRICT),--strict,)

telemetry:
	$(PYTHON) mcp/telemetry_server.py
