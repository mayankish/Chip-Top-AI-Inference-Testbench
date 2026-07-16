"""weight_load_seq.py -- loads a single known weight matrix and waits
for STATUS.weight_loaded (test_weight_load.py's scenario).

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
from tb.sequences.base_sequence import ChipTopBaseSequence, load_weights


class WeightLoadSeq(ChipTopBaseSequence):
    """Loads one weight matrix via DMA and waits for it to land.

    Does not touch activations or trigger an inference -- isolates
    exactly the autonomous weight-load path described in
    chip_top.v's header, matching test_weight_load.py's scenario.
    """

    def __init__(self, name, env, weights):
        """Construct the sequence.

        Args:
            name: pyuvm sequence name.
            env: the ChipTopEnv instance.
            weights: (N, N) int8 numpy array to load.
        """
        super().__init__(name, env)
        self.weights = weights

    async def body(self):
        """Run the weight load and wait for STATUS.weight_loaded."""
        await load_weights(self.env, self.weights)
