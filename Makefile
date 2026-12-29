DOCFORMATTER := uv run docformatter --in-place --pre-summary-newline --recursive --wrap-summaries 88 --wrap-descriptions 88 src/imageanalysis/
PYPROJECT_FMT := uv run pyproject-fmt ./pyproject.toml
RUFF_FORMAT := uv run ruff format
PYRIGHT := uv run pyright
RUFF_CHECK := uv run ruff check --fix
PYREFLY := uv run pyrefly check src
TY := uv run ty check src

.DEFAULT_GOAL := help
.PHONY: help doctor check test lint lint-pyright lint-ruff lint-pyrefly lint-ty requirements base-yml \
	format format-pyproject format-doc format-code

help: ## list targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  %-26s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

doctor: ## check local tool versions
	@for t in uv java lefthook; do \
		printf "%-9s" "$$t"; command -v $$t >/dev/null 2>&1 && echo "$$(command -v $$t)" || echo "missing"; \
	done
	@uv --version
	@printf "python   %s (.python-version %s)\n" "$$(uv run python -c 'import platform; print(platform.python_version())')" "$$(cat .python-version)"
	@java -version 2>&1 | head -1
	@test -f "$$(git rev-parse --git-path hooks/pre-commit)" && echo "pre-commit hook installed" || echo "pre-commit hook missing: lefthook install"

check: format lint

test: ## run pytest
	uv run pytest

format-pyproject: ## pyproject-fmt
	$(PYPROJECT_FMT) >/dev/null || $(PYPROJECT_FMT)
format-doc: ## docformatter
	$(DOCFORMATTER) || $(DOCFORMATTER)
format-code: ## ruff format
	$(RUFF_FORMAT)
format: format-pyproject format-doc format-code ## format-pyproject, format-doc, format-code

lint-pyright: ## pyright
	$(PYRIGHT)
lint-ruff: ## ruff check --fix
	$(RUFF_CHECK)
lint-pyrefly: ## pyrefly
	$(PYREFLY)
lint-ty: ## ty
	$(TY)
# run all linters even if one fails, then fail if any did
lint: ## lint-pyright, lint-ruff, lint-pyrefly, lint-ty
	@status=0; \
	$(PYRIGHT) || status=1; \
	$(RUFF_CHECK) || status=1; \
	$(PYREFLY) || status=1; \
	$(TY) || status=1; \
	exit $$status

requirements: ## export requirements.txt from uv.lock
	uv export --quiet --locked --no-dev --no-hashes --format requirements.txt -o requirements.txt
base-yml: ## set the python version in base.yml from .python-version
	uv run python scripts/sync_base_yml.py
