PY := PYTHONPATH=src .venv/bin/python
OMP_NUM_THREADS ?= 4
export OMP_NUM_THREADS

.PHONY: setup native test test-fast lint data demo reproduce final benchmark report titan clean

setup:            ## virtualenv, dependencies, native module
	scripts/dev_install.sh
native:           ## rebuild the native module only
	scripts/dev_install.sh --native
test:
	.venv/bin/python -m pytest
test-fast:
	.venv/bin/python -m pytest -m "not slow"
lint:
	.venv/bin/ruff check .
data:             ## about 305 MB of downloads, see configs/data.toml
	$(PY) -m alphaforge.cli fetch
	$(PY) -m alphaforge.cli prepare
demo:             ## whole pipeline on synthetic data, no downloads
	$(PY) -m alphaforge.cli demo
reproduce:        ## every development-day experiment
	$(PY) -m alphaforge.cli run configs/experiments/*.toml
final:            ## the single evaluation on the held-out day
	$(PY) -m alphaforge.cli final
benchmark:
	$(PY) -m alphaforge.cli benchmark
report:
	$(PY) -m alphaforge.cli report
titan:            ## optional, TITAN_DIR=../TitanExchange to use a local checkout
	cmake -S integrations/titan_exporter -B build/titan -DTITAN_DIR="$(TITAN_DIR)"
	cmake --build build/titan -j 2
clean:
	rm -rf build src/alphaforge/_core*.so
