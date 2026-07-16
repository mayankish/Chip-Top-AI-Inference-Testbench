#!/usr/bin/env bash
# =============================================================================
# run_all_tests.sh -- runs every test in tb/tests/ in ONE cocotb
# simulation invocation (comma-separated MODULE list), so that
# cocotb-coverage's coverage_db accumulates cumulatively across all six
# tests and tb/tests/test_stress.py's final report reflects the whole
# suite, not just itself. Backs the Makefile's `test-all` target.
#
# Author: Mayank Kumar Singh
# Date: 2026-07-10
# Version: 1.0
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# Falls back to the same six-test list the Makefile defines, so this
# script also works when invoked directly (bash scripts/run_all_tests.sh)
# rather than only through `make test-all`.
DEFAULT_MODULES="tb.tests.test_weight_load,tb.tests.test_single_inference,tb.tests.test_back_to_back,tb.tests.test_boundary_conditions,tb.tests.test_random_regression,tb.tests.test_stress"
MODULES="${ALL_TEST_MODULES:-$DEFAULT_MODULES}"

echo "============================================================"
echo "run_all_tests.sh: running the full P2 regression suite"
echo "  modules: $MODULES"
echo "============================================================"

make sim MODULE="$MODULES"
STATUS=$?

echo "============================================================"
if [ "$STATUS" -eq 0 ]; then
    echo "run_all_tests.sh: all test modules completed (see per-test PASS/FAIL above)"
else
    echo "run_all_tests.sh: FAILED (exit code $STATUS)"
fi
echo "============================================================"

exit "$STATUS"
