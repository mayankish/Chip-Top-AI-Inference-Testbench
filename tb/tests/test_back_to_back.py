"""test_back_to_back.py -- runs 10 consecutive inferences with zero
idle cycles between them, each using a unique random matrix pair
(seeds 0-9), and checks INFER_COUNT reaches exactly 10.

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
import cocotb
from pyuvm import ConfigDB, uvm_root, uvm_test

from tb import initial_reset, start_clock
from tb.env.chip_top_env import ChipTopEnv
from tb.sequences.back_to_back_seq import BackToBackSeq

BACK_TO_BACK_COUNT = 10
BACK_TO_BACK_SEED_START = 0


class BackToBackTest(uvm_test):
    """Runs BackToBackSeq for 10 zero-gap inferences and checks
    INFER_COUNT == 10 and every inference passed the scoreboard.
    """

    def build_phase(self):
        """Register the DUT handle and build the environment."""
        ConfigDB().set(None, "*", "DUT", cocotb.top)
        self.env = ChipTopEnv("env", self)

    async def run_phase(self):
        """Run 10 back-to-back inferences and check the final tallies."""
        self.raise_objection()
        await start_clock(cocotb.top)
        await initial_reset(cocotb.top)

        seq = BackToBackSeq(
            "back_to_back_seq",
            self.env,
            count=BACK_TO_BACK_COUNT,
            seed_start=BACK_TO_BACK_SEED_START,
            gap_cycles=0,
        )
        await seq.start()

        assert len(seq.infer_counts) == BACK_TO_BACK_COUNT
        assert seq.infer_counts[-1] == BACK_TO_BACK_COUNT, (
            f"expected final INFER_COUNT == {BACK_TO_BACK_COUNT}, "
            f"got {seq.infer_counts[-1]} (full sequence: {seq.infer_counts})"
        )

        infer_count = await self.env.csr_agent.read_reg("INFER_COUNT")
        assert infer_count == BACK_TO_BACK_COUNT, (
            f"expected INFER_COUNT CSR == {BACK_TO_BACK_COUNT}, got {infer_count}"
        )
        assert self.env.scoreboard.pass_count == BACK_TO_BACK_COUNT, (
            f"expected scoreboard.pass_count == {BACK_TO_BACK_COUNT}, "
            f"got {self.env.scoreboard.pass_count}"
        )
        assert self.env.scoreboard.fail_count == 0

        self.logger.info(
            f"test_back_to_back: PASSED -- {BACK_TO_BACK_COUNT}/{BACK_TO_BACK_COUNT} "
            f"inferences passed with zero idle cycles, INFER_COUNT == {infer_count}"
        )
        self.drop_objection()


@cocotb.test()
async def test_back_to_back(dut):
    """10 consecutive inferences, zero idle cycles, unique random
    matrix pairs -- all must pass and INFER_COUNT must reach 10.
    """
    await uvm_root().run_test("BackToBackTest")
