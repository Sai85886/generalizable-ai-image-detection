PYTHON ?= python
RESNET_PREDICTIONS := results/preds/resnet18_clean_seed0.csv
MODELS ?= CLIP=results/preds/clip_clean_seed0.csv ViT-Tiny=results/preds/vit_tiny_clean_seed0.csv
MODELS += $(if $(wildcard $(RESNET_PREDICTIONS)),ResNet-18=$(RESNET_PREDICTIONS))

DATA_ROOT ?= ../genimage_processed
CORRUPTED_TEST_ROOT ?= $(DATA_ROOT)/corrupted_test

.PHONY: evaluate prepare-corruptions
evaluate:
	@$(PYTHON) -B src/compare_clean.py $(MODELS)

	@$(PYTHON) -B src/compare_robustness.py

prepare-corruptions:
	@$(PYTHON) -B src/prepare_corrupted_test.py --data-root "$(DATA_ROOT)" --output "$(CORRUPTED_TEST_ROOT)"
