"""test_random_regression.py -- 100 random INT8 matrix pairs (seeds
100-199), each run through a full weight-load -> inference -> check
cycle, reporting pass_count/fail_count/total_cycles/
avg_inference_latency_ns.

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
import cocotb
from cocotb.utils import get_sim_time
from pyuvm import ConfigDB, uvm_root, uvm_test

from tb import CLK_PERIOD_NS, initial_reset, start_clock
from tb.env.chip_top_env import ChipTopEnv
from tb.golden.matmul_golden import generate_random_pair
from tb.sequences.inference_seq import InferenceSeq

REGRESSION_COUNT = 100
REGRESSION_SEED_START = 100


class RandomRegressionTest(uvm_test):
    """Runs REGRESSION_COUNT random inference pairs and reports the
    spec's four summary statistics.
    """

    def build_phase(self):
        """Register the DUT handle and build the environment."""
        ConfigDB().set(None, "*", "DUT", cocotb.top)
        self.env = ChipTopEnv("env", self)

    async def run_phase(self):
        """Run REGRESSION_COUNT random inferences and check the final
        tallies.
        """
        self.raise_objection()
        await start_clock(cocotb.top)
        await initial_reset(cocotb.top)

        start_time_ns = get_sim_time(units="ns")
        for i in range(REGRESSION_COUNT):
            weights, activations = generate_random_pair(seed=REGRESSION_SEED_START + i)
            seq = InferenceSeq(f"regression_seq_{i}", self.env, weights, activations)
            await seq.start()
        end_time_ns = get_sim_time(units="ns")

        total_time_ns = end_time_ns - start_time_ns
        total_cycles = int(total_time_ns / CLK_PERIOD_NS)
        avg_inference_latency_ns = total_time_ns / REGRESSION_COUNT

        pass_count = self.env.scoreboard.pass_count
        fail_count = self.env.scoreboard.fail_count
        error_count = await self.env.csr_agent.read_reg("ERROR_COUNT")

        self.logger.info(
            f"test_random_regression: pass_count={pass_count} fail_count={fail_count} "
            f"total_cycles={total_cycles} avg_inference_latency_ns={avg_inference_latency_ns:.1f}"
        )

        assert pass_count == REGRESSION_COUNT, (
            f"expected pass_count == {REGRESSION_COUNT}, got {pass_count}"
        )
        assert fail_count == 0, f"expected fail_count == 0, got {fail_count}"
        assert error_count == 0, f"expected ERROR_COUNT CSR == 0, got {error_count}"

        self.logger.info(
            f"test_random_regression: PASSED -- {pass_count}/{REGRESSION_COUNT} pass, "
            f"ERROR_COUNT == 0"
        )
        self.drop_objection()


@cocotb.test()
async def test_random_regression(dut):
    """100 random INT8 matrix pairs, each independently checked against
    matmul_golden; ERROR_COUNT must stay at 0 throughout.
    """
    await uvm_root().run_test("RandomRegressionTest")
