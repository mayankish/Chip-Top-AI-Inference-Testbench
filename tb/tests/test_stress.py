"""test_stress.py -- 500 random matrix pairs (seeds 500-999), measuring
min/max/avg inference latency and throughput, with an ERROR_COUNT check
every 100 inferences. Runs last in the regression order (see
Makefile/ALL_TEST_MODULES) and prints + exports the final CUMULATIVE
functional coverage report, since cocotb-coverage's coverage_db is
shared across every test run in the same simulation invocation.

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.1
"""
import os

import cocotb
from cocotb_coverage.coverage import coverage_db
from pyuvm import ConfigDB, uvm_root, uvm_test

from tb import initial_reset, start_clock
from tb.coverage import functional_coverage as fc
from tb.env.chip_top_env import ChipTopEnv
from tb.sequences.stress_seq import DEFAULT_CHECK_INTERVAL, StressSeq

STRESS_COUNT = 500
STRESS_SEED_START = 500

COVERAGE_XML_PATH = os.path.join("sim_build", "coverage.xml")
COVERAGE_YAML_PATH = os.path.join("sim_build", "coverage.yml")


class StressTest(uvm_test):
    """Runs StressSeq for STRESS_COUNT random inferences, reports
    latency/throughput, and prints + exports the cumulative coverage
    report.
    """

    def build_phase(self):
        """Register the DUT handle and build the environment."""
        ConfigDB().set(None, "*", "DUT", cocotb.top)
        self.env = ChipTopEnv("env", self)

    async def run_phase(self):
        """Run the stress sequence, check the final tallies, and print
        + export the final coverage report.
        """
        self.raise_objection()
        await start_clock(cocotb.top)
        await initial_reset(cocotb.top)

        seq = StressSeq(
            "stress_seq",
            self.env,
            count=STRESS_COUNT,
            seed_start=STRESS_SEED_START,
            check_interval=DEFAULT_CHECK_INTERVAL,
        )
        await seq.start()

        min_ns, max_ns, avg_ns = seq.latency_stats()
        self.logger.info(
            f"test_stress: latency min={min_ns:.1f}ns max={max_ns:.1f}ns avg={avg_ns:.1f}ns"
        )
        self.logger.info(f"test_stress: throughput={seq.throughput_per_sec:.2f} inferences/second")
        print(f"test_stress: throughput={seq.throughput_per_sec:.2f} inferences/second")

        assert self.env.scoreboard.pass_count == STRESS_COUNT, (
            f"expected scoreboard.pass_count == {STRESS_COUNT}, "
            f"got {self.env.scoreboard.pass_count}"
        )
        assert self.env.scoreboard.fail_count == 0

        error_count = await self.env.csr_agent.read_reg("ERROR_COUNT")
        assert error_count == 0, f"expected ERROR_COUNT CSR == 0, got {error_count}"

        overall_coverage = fc.report()

        self._export_coverage()

        assert overall_coverage >= fc.MIN_COVERAGE_PERCENT, (
            f"cumulative functional coverage {overall_coverage:.2f}% is below the "
            f"required {fc.MIN_COVERAGE_PERCENT}% minimum"
        )

        self.logger.info(
            f"test_stress: PASSED -- {STRESS_COUNT}/{STRESS_COUNT} pass, "
            f"cumulative coverage {overall_coverage:.2f}%"
        )
        self.drop_objection()

    def _export_coverage(self):
        """Persist the cumulative coverage_db to sim_build/coverage.xml
        and coverage.yml, so scripts/generate_report.py (the
        Makefile's `coverage` target) can produce a report without
        re-running the simulation.
        """
        os.makedirs(os.path.dirname(COVERAGE_XML_PATH), exist_ok=True)
        coverage_db.export_to_xml(filename=COVERAGE_XML_PATH)
        coverage_db.export_to_yaml(filename=COVERAGE_YAML_PATH)
        self.logger.info(f"test_stress: coverage exported to {COVERAGE_XML_PATH}")


@cocotb.test()
async def test_stress(dut):
    """500 random matrix pairs, latency/throughput measurement, and the
    final cumulative functional-coverage report/gate/export.
    """
    await uvm_root().run_test("StressTest")
