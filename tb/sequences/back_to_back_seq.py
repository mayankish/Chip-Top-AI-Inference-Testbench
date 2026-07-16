"""back_to_back_seq.py -- runs a configurable number of consecutive
inferences, each with a unique random matrix pair
(test_back_to_back.py's scenario: 10 inferences, zero idle cycles,
seeds 0-9).

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
from cocotb.triggers import RisingEdge

from tb.golden.matmul_golden import generate_random_pair
from tb.sequences.base_sequence import ChipTopBaseSequence


class BackToBackSeq(ChipTopBaseSequence):
    """Runs `count` consecutive inferences with unique random matrix
    pairs (seeds seed_start .. seed_start+count-1), each preceded by
    exactly `gap_cycles` idle clock cycles (0 for a true
    zero-idle-cycle back-to-back run).
    """

    def __init__(self, name, env, count, seed_start=0, gap_cycles=0):
        """Construct the sequence.

        Args:
            name: pyuvm sequence name.
            env: the ChipTopEnv instance.
            count: number of consecutive inferences to run.
            seed_start: first seed; inference i uses seed
                seed_start + i.
            gap_cycles: idle clock cycles inserted before each
                inference after the first (0 for zero-idle-cycle
                back-to-back operation).
        """
        super().__init__(name, env)
        self.count = count
        self.seed_start = seed_start
        self.gap_cycles = gap_cycles
        self.infer_counts = []

    async def body(self):
        """Run all `count` inferences back to back."""
        for i in range(self.count):
            gap = self.gap_cycles if i > 0 else 0
            for _ in range(gap):
                await RisingEdge(self.env.dut.clk)

            weights, activations = generate_random_pair(seed=self.seed_start + i)
            infer_count = await self.run_one(weights, activations, gap_cycles=gap)
            self.infer_counts.append(infer_count)
