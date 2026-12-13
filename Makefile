PYTHON ?= python3
ITER ?= 001

.PHONY: new-iter validate-c1 validate-c1-audited validate-c2 validate-c3 validate-c4 validate-all

new-iter:
	mkdir -p runs/iter_$(ITER)
	@echo "Initialized runs/iter_$(ITER)/"

# Raw world state (after Agent 1): schema + checksum only.
validate-c1:
	$(PYTHON) contracts/validate.py c1 $(ITER)

# After Gate 1.5: also requires epistemic_status == "audited".
validate-c1-audited:
	$(PYTHON) contracts/validate.py c1 $(ITER) --require-audited

validate-c2:
	$(PYTHON) contracts/validate.py c2 $(ITER)

validate-c3:
	$(PYTHON) contracts/validate.py c3 $(ITER)

validate-c4:
	$(PYTHON) contracts/validate.py c4 $(ITER)

validate-all: validate-c1-audited validate-c2 validate-c3 validate-c4
