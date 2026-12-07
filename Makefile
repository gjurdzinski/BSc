# Entry point added during the 2026 cleanup. It wraps the original tooling:
# GloVe/Makefile (unchanged) builds the C tools, and Docker provides the
# Python 2.7 toolchain that the preprocessing scripts need.

DOCKER     ?= docker
IMAGE      ?= bsc-glove-py27
SAMPLE_URL ?= https://wolnelektury.pl/media/book/txt/pan-tadeusz.txt

DICT_DIR := polimorfologik
DICT_URL := https://github.com/morfologik/polimorfologik/releases/download/2.1/polimorfologik-2.1.zip
DICT     := $(DICT_DIR)/polimorfologik-2.1-lowercase.txt
DEMO_OUT := build/demo

# Run in the image as the current user, with the repository mounted read-only at /src
DOCKER_RUN = $(DOCKER) run --rm --user "$$(id -u):$$(id -g)" -v "$(CURDIR)":/src:ro

.DEFAULT_GOAL := help
.PHONY: help build image dictionary demo shell clean

help: ## Show available targets
	@grep -E '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-12s %s\n", $$1, $$2}'

build: ## Compile the C tools natively into GloVe/build/
	$(MAKE) -C GloVe

image: ## Build the Docker image (Python 2.7, gcc, numpy)
	$(DOCKER) build -t $(IMAGE) - < Dockerfile

dictionary: $(DICT) ## Download PoliMorfologik 2.1 and lowercase + sort it into polimorfologik/

$(DICT): | image
	mkdir -p $(DICT_DIR)
	curl -fL -o $(DICT_DIR)/polimorfologik-2.1.zip $(DICT_URL)
	$(DOCKER_RUN) -v "$(CURDIR)/$(DICT_DIR)":/dict -w /dict $(IMAGE) bash -euc '\
		python -m zipfile -e polimorfologik-2.1.zip . && \
		python /src/scripts/lowercase.py polimorfologik-2.1.txt lowercase.tmp && \
		LC_ALL=C sort -t";" -k2,2 -o sorted.tmp lowercase.tmp && \
		mv sorted.tmp polimorfologik-2.1-lowercase.txt && \
		rm lowercase.tmp polimorfologik-2.1.txt polimorfologik-2.1.zip'

demo: image dictionary ## Train a small model with GloVe/demo50.sh in Docker; results in build/demo/
	mkdir -p $(DEMO_OUT)
	$(DOCKER_RUN) -v "$(CURDIR)/$(DEMO_OUT)":/out -e SAMPLE_URL="$(SAMPLE_URL)" $(IMAGE) bash /src/tools/demo.sh

shell: image ## Open a shell in the Docker image with the repository at /work (read-write)
	$(DOCKER) run --rm -it --user "$$(id -u):$$(id -g)" -v "$(CURDIR)":/work -w /work $(IMAGE) bash

clean: ## Remove build outputs (GloVe/build/ and build/)
	$(MAKE) -C GloVe clean
	rm -rf build
