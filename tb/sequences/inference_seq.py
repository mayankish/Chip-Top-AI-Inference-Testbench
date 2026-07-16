"""inference_seq.py -- runs one complete weight-load -> activation-
load -> trigger -> check inference cycle (test_single_inference.py's
scenario, and reused directly by test_boundary_conditions.py and
test_random_regression.py).

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
from tb.sequences.base_sequence import ChipTopBaseSequence


class InferenceSeq(ChipTopBaseSequence):
    """Runs exactly one full inference for a given (weights,
    activations) pair and scoreboard-checks the result.
    """

    def __init__(self, name, env, weights, activations, gap_cycles=0):
        """Construct the sequence.

        Args:
            name: pyuvm sequence name.
            env: the ChipTopEnv instance.
            weights: (N, N) int8 numpy array.
            activations: (N, N) int8 numpy array.
            gap_cycles: idle cycles observed before this inference
                started, sampled into back_to_back_cg.cp_gap_cycles.
        """
        super().__init__(name, env)
        self.weights = weights
        self.activations = activations
        self.gap_cycles = gap_cycles
        self.infer_count = None

    async def body(self):
        """Run the full load -> trigger -> check cycle."""
        self.infer_count = await self.run_one(
            self.weights, self.activations, gap_cycles=self.gap_cycles
        )
