# SPDX-FileCopyrightText: 2026 The Twin Odometer contributors
# SPDX-License-Identifier: Apache-2.0
#
# make reproduce   install pinned dependencies in .venv and run the experiment
# make test        run the tests
# make demo        watch the meter move for one synthetic person

PYTHON ?= python3
VENV   := .venv
BIN    := $(VENV)/bin

.PHONY: reproduce test demo clean

$(BIN)/activate: requirements.txt requirements-dev.txt
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --quiet --upgrade pip
	$(BIN)/pip install --quiet -r requirements-dev.txt
	touch $(BIN)/activate

reproduce: $(BIN)/activate
	$(BIN)/python -m twin_odometer.experiment

test: $(BIN)/activate
	$(BIN)/python -m pytest -q

demo: $(BIN)/activate
	$(BIN)/python -m twin_odometer.demo

clean:
	rm -rf $(VENV) results .pytest_cache
