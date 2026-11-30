PYTHON ?= python
RESNET_PREDICTIONS := results/preds/resnet18_clean_seed0.csv
MODELS ?= CLIP=results/preds/clip_clean_seed0.csv ViT-Tiny=results/preds/vit_tiny_clean_seed0.csv
MODELS += $(if $(wildcard $(RESNET_PREDICTIONS)),ResNet-18=$(RESNET_PREDICTIONS))

.PHONY: evaluate
evaluate:
	@$(PYTHON) -B src/compare_clean.py $(MODELS)
