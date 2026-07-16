"""test_single_inference.py -- identity-weight sanity check: loads an
8x8 identity weight matrix and a known activation matrix, triggers one
inference, and verifies output == activation matrix exactly
(identity @ A == A).

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
import cocotb
import numpy as np
from pyuvm import ConfigDB, uvm_root, uvm_test

from tb import N, initial_reset, start_clock
from tb.env.chip_top_env import ChipTopEnv
from tb.golden.matmul_golden import generate_random_pair
from tb.sequences.inference_seq import InferenceSeq

IDENTITY_WEIGHTS = np.eye(N, dtype=np.int8)
# A fixed-seed matrix counts as "known" here -- see test_weight_load.py's
# module docstring for the same reasoning.
KNOWN_ACTIVATIONS, _ = generate_random_pair(seed=99)


class SingleInferenceTest(uvm_test):
    """Runs InferenceSeq once with identity weights and checks that
    output_bram exactly equals the activation matrix.
    """

    def build_phase(self):
        """Register the DUT handle and build the environment."""
        ConfigDB().set(None, "*", "DUT", cocotb.top)
        self.env = ChipTopEnv("env", self)

    async def run_phase(self):
        """Run one inference with identity weights and check the
        result -- InferenceSeq's own call into
        env.scoreboard.check_inference() already performs the
        element-by-element comparison against matmul_golden.compute();
        this test additionally asserts the identity-specific property
        (output == activations) as an extra, more intuitive check.
        """
        self.raise_objection()
        await start_clock(cocotb.top)
        await initial_reset(cocotb.top)

        seq = InferenceSeq(
            "single_inference_seq", self.env, IDENTITY_WEIGHTS, KNOWN_ACTIVATIONS
        )
        await seq.start()

        dut = cocotb.top
        mismatches = []
        for row in range(N):
            for col in range(N):
                flat_index = row * N + col
                got = int(dut.u_output_bram.mem[flat_index].value.signed_integer)
                exp = int(KNOWN_ACTIVATIONS[row][col])
                if got != exp:
                    mismatches.append((row, col, got, exp))

        assert not mismatches, (
            f"test_single_inference: identity @ activations != activations, "
            f"{len(mismatches)} mismatch(es): {mismatches}"
        )
        assert self.env.scoreboard.pass_count == 1, (
            f"expected scoreboard.pass_count == 1, got {self.env.scoreboard.pass_count}"
        )
        assert self.env.scoreboard.fail_count == 0

        self.logger.info(
            f"test_single_inference: PASSED -- all {N * N} INT32 elements "
            f"match golden exactly (identity @ A == A)"
        )
        self.drop_objection()


@cocotb.test()
async def test_single_inference(dut):
    """Identity weight matrix times a known activation matrix must
    reproduce the activation matrix exactly.
    """
    await uvm_root().run_test("SingleInferenceTest")
