# =============================================================================
# Makefile -- P2 chip_top_inference_tb
# Description: cocotb/pyuvm simulation flow for the AI inference SOC
#              testbench. Uses cocotb's real Makefile.sim include (the
#              spec's own Makefile section sketches a `cocotb-run`
#              command that is not an installed executable in this
#              toolchain; this file implements the same target names
#              -- sim/test-all/coverage/clean/regression -- with the
#              actual working cocotb 1.8.0 flow, matching every other
#              project in this portfolio).
# Author:      Mayank Kumar Singh
# Date:        2026-07-10
# Version:     1.1
# =============================================================================
SIM ?= icarus
TOPLEVEL_LANG ?= verilog
TOPLEVEL := chip_top

RTL_DIR := rtl
VERILOG_SOURCES = \
	$(RTL_DIR)/mac_pe.v \
	$(RTL_DIR)/systolic_array.v \
	$(RTL_DIR)/weight_loader.v \
	$(RTL_DIR)/axi4s_dma.v \
	$(RTL_DIR)/output_bram.v \
	$(RTL_DIR)/csr_block.v \
	$(RTL_DIR)/axi_crossbar.v \
	$(RTL_DIR)/chip_top.v

# Every test module, in the exact order tb/tests/test_stress.py assumes
# it runs last (its coverage report/export is CUMULATIVE across every
# test that ran before it in the same simulation invocation, since
# cocotb-coverage's coverage_db is a single process-wide singleton).
# scripts/run_all_tests.sh uses this same list.
ALL_TEST_MODULES := tb.tests.test_weight_load,tb.tests.test_single_inference,tb.tests.test_back_to_back,tb.tests.test_boundary_conditions,tb.tests.test_random_regression,tb.tests.test_stress

# Default single-test MODULE, matching the spec's literal Makefile
# section; override with `make sim MODULE=tb.tests.test_xxx`, or use
# `make test-all` / `make regression` to run the full suite.
MODULE ?= tb.tests.test_random_regression

export PYTHONPATH := $(CURDIR):$(PYTHONPATH)
export COCOTB_RESULTS_FILE := sim_build/results.xml
export ALL_TEST_MODULES

include $(shell cocotb-config --makefiles)/Makefile.sim

.PHONY: test-all coverage regression

test-all:
	bash scripts/run_all_tests.sh

coverage:
	python3 scripts/generate_report.py

clean::
	rm -rf sim_build __pycache__ tb/__pycache__ tb/*/__pycache__ tb/*/*/__pycache__ results.xml coverage.xml *.vcd

regression: clean test-all coverage
