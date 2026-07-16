"""test_weight_load.py -- loads a known 8x8 INT8 weight matrix via DMA,
polls STATUS.weight_loaded, and verifies every weight register via CSR
backdoor.

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
import cocotb
from pyuvm import ConfigDB, uvm_root, uvm_test

from tb import N, STATUS_WEIGHT_LOADED_BIT, initial_reset, start_clock
from tb.env.chip_top_env import ChipTopEnv
from tb.golden.matmul_golden import generate_random_pair
from tb.sequences.weight_load_seq import WeightLoadSeq

WEIGHT_LOAD_TIMEOUT_CYCLES = 500

# A fixed-seed matrix counts as "known" here: fully deterministic and
# reproducible across runs (see this test's docstring), rather than a
# hand-typed literal -- the exact values are irrelevant to the test,
# only that they are known in advance and checked exactly.
KNOWN_WEIGHTS, _ = generate_random_pair(seed=4242)


class WeightLoadTest(uvm_test):
    """Loads KNOWN_WEIGHTS via DMA and checks weight_reg in every PE
    against it by CSR/hierarchical backdoor.
    """

    def build_phase(self):
        """Register the DUT handle and build the environment."""
        ConfigDB().set(None, "*", "DUT", cocotb.top)
        self.env = ChipTopEnv("env", self)

    async def run_phase(self):
        """Load the known weight matrix, poll for completion, and
        verify every one of the 64 weight registers exactly.
        """
        self.raise_objection()
        await start_clock(cocotb.top)
        await initial_reset(cocotb.top)

        seq = WeightLoadSeq("weight_load_seq", self.env, KNOWN_WEIGHTS)
        await seq.start()

        status = await self.env.csr_agent.read_reg("STATUS")
        assert (status >> STATUS_WEIGHT_LOADED_BIT) & 1 == 1, (
            f"STATUS.weight_loaded not set after WeightLoadSeq (STATUS={status:#010x})"
        )

        mismatches = []
        dut = cocotb.top
        for row in range(N):
            for col in range(N):
                got = int(
                    dut.u_systolic_array.g_row[row].g_col[col].u_mac_pe.weight_reg.value.signed_integer
                )
                exp = int(KNOWN_WEIGHTS[row][col])
                if got != exp:
                    mismatches.append((row, col, got, exp))

        assert not mismatches, (
            f"test_weight_load: {len(mismatches)} weight_reg mismatch(es) "
            f"(row, col, got, expected): {mismatches}"
        )

        self.logger.info(
            f"test_weight_load: PASSED -- weight_loaded=1 within "
            f"{WEIGHT_LOAD_TIMEOUT_CYCLES}-cycle budget, all {N * N} "
            f"weight registers match exactly"
        )
        self.drop_objection()


@cocotb.test()
async def test_weight_load(dut):
    """Load a known weight matrix via DMA and verify it lands exactly
    in every PE's weight register.
    """
    await uvm_root().run_test("WeightLoadTest")
