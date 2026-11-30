PYTHON ?= python

DATA_ROOT ?= ../genimage_processed
CORRUPTED_TEST_ROOT ?= $(DATA_ROOT)/corrupted_test

.PHONY: evaluate prepare-corruptions
evaluate:
	@$(PYTHON) -B src/compare_clean.py

	@$(PYTHON) -B src/compare_robustness.py

prepare-corruptions:
	@$(PYTHON) -B src/prepare_corrupted_test.py --data-root "$(DATA_ROOT)" --output "$(CORRUPTED_TEST_ROOT)"
