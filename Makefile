PYTHON ?= python

DATA_ROOT ?= ../genimage_processed
CORRUPTED_TEST_ROOT ?= $(DATA_ROOT)/corrupted_test

.PHONY: evaluate prepare-corruptions
evaluate:
	@$(PYTHON) -B -m src.compare_clean
	@$(PYTHON) -B -m src.compare_robustness

prepare-corruptions:
	@$(PYTHON) -B -m src.prepare_corrupted_test --data-root "$(DATA_ROOT)" --output "$(CORRUPTED_TEST_ROOT)"
