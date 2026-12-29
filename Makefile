# Linux/macOS task runner. Runs uv directly; it covers every poe task in
# pyproject.toml (Windows: `uv run poe <task>`) plus help, doctor, check, test-matlab.

# MATLAB binary for the reference and test-matlab targets; override with
# `make test-matlab MATLAB=/path/to/matlab`
MATLAB ?= /Applications/MATLAB_R2026a.app/bin/matlab

DOCFORMATTER := uv run docformatter --in-place --pre-summary-newline --recursive --wrap-summaries 88 --wrap-descriptions 88 src/heemskerklab/
PYPROJECT_FMT := uv run pyproject-fmt ./pyproject.toml
RUFF_FORMAT := uv run ruff format
PYRIGHT := uv run pyright
RUFF_CHECK := uv run ruff check --fix
PYREFLY := uv run pyrefly check src
TY := uv run ty check src tests
METADATA_REFERENCE := MATLAB="$(MATLAB)" uv run python tests/matlab_reference/metadata_reference.py
# run as modules from tests/ so they can import the metadata generator
SHARED_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.shared_reference
PREPROCESSING_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.preprocessing_reference
POSITION_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.position_reference
POSITIONS_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.positions_reference
COLONY_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.colony_reference
TIMETRACES_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.timetraces_reference
CELLSTATS_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.cellstats_reference
LINEAGETRACE_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.lineagetrace_reference
STITCH_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.stitch_reference
COMBINESEG_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.combineseg_reference
QUANTIFICATION_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.quantification_reference
MIP_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.mip_reference
RADIAL_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.radial_reference
CLEANUPSTACK_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.cleanupstack_reference
FIXEDINTEGRATEDZ_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.fixedintegratedz_reference
RADIAL2D_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.radial2d_reference
ANALYSIS_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.analysis_reference
OVERVIEW_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.overview_reference
PREVIEWS_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.previews_reference
MAKEPOSITIONS_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.makepositions_reference
MAKEXSECTIONS_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.makexsections_reference
ZSTACKS_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.zstacks_reference
SUMCHANNELS_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.sumchannels_reference
HEATMAPS_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.heatmaps_reference
DIRTYSEG_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.dirtyseg_reference
LIVEFIXED_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.livefixed_reference
NUCSEG_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.nucseg_reference
MULTIZ_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.multiz_reference
XSECTION_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.xsection_reference
FIXEDINTEGRATED_REFERENCE := cd tests && MATLAB="$(MATLAB)" uv run python -m matlab_reference.fixedintegrated_reference
BENCH_MATLAB := cd tests && MATLAB="$(MATLAB)" uv run python -m benchmarks.bench_matlab

.DEFAULT_GOAL := help
.PHONY: help doctor check test bench-matlab format format-pyproject format-doc format-code \
	lint lint-pyright lint-ruff lint-pyrefly lint-ty requirements base-yml \
	matlab-reference matlab-reference-metadata matlab-reference-shared \
	matlab-reference-preprocessing matlab-reference-position matlab-reference-positions matlab-reference-colony matlab-reference-timetraces matlab-reference-cellstats matlab-reference-lineagetrace matlab-reference-stitch matlab-reference-combineseg matlab-reference-quantification matlab-reference-mip matlab-reference-overview matlab-reference-previews matlab-reference-makepositions matlab-reference-makexsections matlab-reference-sumchannels matlab-reference-heatmaps matlab-reference-dirtyseg matlab-reference-livefixed matlab-reference-nucseg matlab-reference-multiz matlab-reference-xsection matlab-reference-radial matlab-reference-radial2d matlab-reference-cleanupstack matlab-reference-analysis matlab-reference-fixedintegrated matlab-reference-fixedintegratedz matlab-reference-zstacks \
	test-matlab test-matlab-metadata test-matlab-shared test-matlab-preprocessing \
	test-matlab-position test-matlab-positions test-matlab-colony test-matlab-timetraces test-matlab-cellstats test-matlab-lineagetrace test-matlab-stitch test-matlab-combineseg test-matlab-quantification test-matlab-mip test-matlab-overview test-matlab-radial test-matlab-radial2d test-matlab-cleanupstack test-matlab-analysis test-notebooks

help: ## list targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  %-26s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

doctor: ## check local tool versions
	@for t in uv java lefthook; do \
		printf "%-9s" "$$t"; command -v $$t >/dev/null 2>&1 && echo "$$(command -v $$t)" || echo "missing"; \
	done
	@printf "%-9s" matlab; test -x "$(MATLAB)" && echo "$(MATLAB)" || echo "missing at $(MATLAB); set MATLAB=/path/to/matlab"
	@uv --version
	@printf "python   %s (.python-version %s)\n" "$$(uv run python -c 'import platform; print(platform.python_version())')" "$$(cat .python-version)"
	@java -version 2>&1 | head -1
	@test -f "$$(git rev-parse --git-path hooks/pre-commit)" && echo "pre-commit hook installed" || echo "pre-commit hook missing: lefthook install"

check: format lint test ## format, lint, test; run before each commit

test: ## pytest, including parity tests against committed MATLAB references
	uv run pytest tests/ -v

# pyproject-fmt and docformatter exit non-zero after rewriting a file; the second
# pass exits 0 if the first fixed everything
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

matlab-reference-metadata: ## regenerate Metadata references with MATLAB
	$(METADATA_REFERENCE)
matlab-reference-shared: ## regenerate strel/imimposemin references with MATLAB
	$(SHARED_REFERENCE)
matlab-reference-preprocessing: ## regenerate preprocessing references with MATLAB
	$(PREPROCESSING_REFERENCE)
matlab-reference-position: ## regenerate Position.extractData references with MATLAB
	$(POSITION_REFERENCE)
matlab-reference-positions: ## regenerate positions.mat references with MATLAB
	$(POSITIONS_REFERENCE)
matlab-reference-colony: ## regenerate Colony references with MATLAB
	$(COLONY_REFERENCE)
matlab-reference-timetraces: ## regenerate makeAvgTimeTraces references with MATLAB
	$(TIMETRACES_REFERENCE)
matlab-reference-cellstats: ## regenerate cellStats references with MATLAB
	$(CELLSTATS_REFERENCE)
matlab-reference-lineagetrace: ## regenerate LineageTrace references with MATLAB
	$(LINEAGETRACE_REFERENCE)
matlab-reference-stitch: ## regenerate stitching references with MATLAB
	$(STITCH_REFERENCE)
matlab-reference-combineseg: ## regenerate combineSegmentations references with MATLAB
	$(COMBINESEG_REFERENCE)
matlab-reference-quantification: ## regenerate singleCellQuantification references with MATLAB
	$(QUANTIFICATION_REFERENCE)
matlab-reference-mip: ## regenerate makeMIP references with MATLAB
	$(MIP_REFERENCE)
matlab-reference-radial: ## regenerate radialPositive and plotRadialProfiles references with MATLAB
	$(RADIAL_REFERENCE)
matlab-reference-cleanupstack: ## regenerate cleanupStack references with MATLAB
	$(CLEANUPSTACK_REFERENCE)
matlab-reference-fixedintegratedz: ## regenerate the analyze_fixed_integrated_Z notebook reference with MATLAB
	$(FIXEDINTEGRATEDZ_REFERENCE)
matlab-reference-radial2d: ## regenerate radialPositive2D, plotRadialPositive2D and radialProfile2D references with MATLAB
	$(RADIAL2D_REFERENCE)
matlab-reference-analysis: ## regenerate countPopulations, scatterMicropattern and micropatternPieVis(Conditions) references with MATLAB
	$(ANALYSIS_REFERENCE)
matlab-reference-overview: ## regenerate makeOverview references with MATLAB
	$(OVERVIEW_REFERENCE)
matlab-reference-previews: ## regenerate the make_previews reference with MATLAB
	$(PREVIEWS_REFERENCE)
matlab-reference-makepositions: ## regenerate the makePositionsNoQuantification reference with MATLAB
	$(MAKEPOSITIONS_REFERENCE)
matlab-reference-makexsections: ## regenerate the makeXsections reference with MATLAB
	$(MAKEXSECTIONS_REFERENCE)
matlab-reference-zstacks: ## regenerate the writeZstacks references with MATLAB
	$(ZSTACKS_REFERENCE)
matlab-reference-sumchannels: ## regenerate the sumChannels reference with MATLAB
	$(SUMCHANNELS_REFERENCE)
matlab-reference-heatmaps: ## regenerate the heatmaps reference with MATLAB
	$(HEATMAPS_REFERENCE)
matlab-reference-dirtyseg: ## regenerate the analyze_snapshots_dirtyseg reference with MATLAB
	$(DIRTYSEG_REFERENCE)
matlab-reference-livefixed: ## regenerate the analyze_live_vs_fixed reference with MATLAB
	$(LIVEFIXED_REFERENCE)
matlab-reference-nucseg: ## regenerate the analyze_nucseg reference with MATLAB
	$(NUCSEG_REFERENCE)
matlab-reference-multiz: ## regenerate the extractDataMultiZ reference with MATLAB
	$(MULTIZ_REFERENCE)
matlab-reference-xsection: ## regenerate the makeXsection and makeSegmentationCrossSection reference with MATLAB
	$(XSECTION_REFERENCE)
matlab-reference-fixedintegrated: ## regenerate the analyze_fixed_integrated reference with MATLAB
	$(FIXEDINTEGRATED_REFERENCE)
matlab-reference: matlab-reference-metadata matlab-reference-shared matlab-reference-preprocessing matlab-reference-position matlab-reference-positions matlab-reference-colony matlab-reference-timetraces matlab-reference-cellstats matlab-reference-lineagetrace matlab-reference-stitch matlab-reference-combineseg matlab-reference-quantification matlab-reference-mip matlab-reference-overview matlab-reference-previews matlab-reference-makepositions matlab-reference-makexsections matlab-reference-sumchannels matlab-reference-heatmaps matlab-reference-dirtyseg matlab-reference-livefixed matlab-reference-nucseg matlab-reference-multiz matlab-reference-xsection matlab-reference-radial matlab-reference-radial2d matlab-reference-cleanupstack matlab-reference-analysis matlab-reference-fixedintegrated matlab-reference-fixedintegratedz matlab-reference-zstacks ## regenerate all MATLAB references

test-matlab-metadata: ## compare Metadata port output with MATLAB, in MATLAB
	$(METADATA_REFERENCE) export check
test-matlab-shared: ## compare strel/imimposemin port output with MATLAB, in MATLAB
	$(SHARED_REFERENCE) export check
test-matlab-preprocessing: ## compare preprocessing port output with MATLAB, in MATLAB
	$(PREPROCESSING_REFERENCE) export check
test-matlab-position: ## compare Position.extractData port output with MATLAB, in MATLAB
	$(POSITION_REFERENCE) export check
test-matlab-positions: ## compare Position.save output with MATLAB positions.mat, in MATLAB
	$(POSITIONS_REFERENCE) export check
test-matlab-colony: ## compare Colony port output with MATLAB, in MATLAB
	$(COLONY_REFERENCE) export check
test-matlab-timetraces: ## compare makeAvgTimeTraces port output with MATLAB, in MATLAB
	$(TIMETRACES_REFERENCE) export check
test-matlab-cellstats: ## compare cellStats port output with MATLAB, in MATLAB
	$(CELLSTATS_REFERENCE) export check
test-matlab-lineagetrace: ## compare LineageTrace port output with MATLAB, in MATLAB
	$(LINEAGETRACE_REFERENCE) export check
test-matlab-stitch: ## compare stitching port output with MATLAB, in MATLAB
	$(STITCH_REFERENCE) export check
test-matlab-combineseg: ## compare combineSegmentations port output with MATLAB, in MATLAB
	$(COMBINESEG_REFERENCE) export check
test-matlab-quantification: ## compare singleCellQuantification port output with MATLAB, in MATLAB
	$(QUANTIFICATION_REFERENCE) export check
test-matlab-mip: ## compare makeMIP port output with MATLAB, in MATLAB
	$(MIP_REFERENCE) export check
test-matlab-radial: ## compare radialPositive and plotRadialProfiles port output with MATLAB, in MATLAB
	$(RADIAL_REFERENCE) export check
test-matlab-cleanupstack: ## compare cleanupStack port output with MATLAB, in MATLAB
	$(CLEANUPSTACK_REFERENCE) export check
test-matlab-radial2d: ## compare radialPositive2D, plotRadialPositive2D and radialProfile2D port output with MATLAB, in MATLAB
	$(RADIAL2D_REFERENCE) export check
test-matlab-analysis: ## compare countPopulations, scatterMicropattern and micropatternPieVis(Conditions) port output with MATLAB, in MATLAB
	$(ANALYSIS_REFERENCE) export check
test-matlab-overview: ## compare makeOverview port output with MATLAB, in MATLAB
	$(OVERVIEW_REFERENCE) export check
test-notebooks: ## run the example notebooks on synthetic data and compare with MATLAB
	uv run --group notebooks python scripts/run_example_notebooks.py
test-matlab: test-matlab-metadata test-matlab-shared test-matlab-preprocessing test-matlab-position test-matlab-positions test-matlab-colony test-matlab-timetraces test-matlab-cellstats test-matlab-lineagetrace test-matlab-stitch test-matlab-combineseg test-matlab-quantification test-matlab-mip test-matlab-overview test-matlab-radial test-matlab-radial2d test-matlab-cleanupstack test-matlab-analysis ## compare all port outputs with MATLAB, in MATLAB

bench-matlab: ## time the shared toolbox ports against MATLAB -> tests/benchmarks/results.md
	$(BENCH_MATLAB)

requirements: ## export requirements.txt from uv.lock
	uv export --quiet --locked --no-dev --no-hashes --format requirements.txt -o requirements.txt
base-yml: ## set the python version in base.yml from .python-version
	uv run python scripts/sync_base_yml.py
