"""test_boundary_conditions.py -- four boundary/corner-case matrix
patterns: all-zero weights, all-zero activations, max-positive x
max-positive (overflow headroom check), and an alternating +127/-128
checkerboard (accumulator sign-extension stress).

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

INT8_MAX = 127
INT8_MIN = -128
# Per spec: max per-element accumulation is N * INT8_MAX * INT8_MAX =
# 8 * 127 * 127 = 129032, far inside INT32 range -- no saturation logic
# is needed anywhere in this design (see mac_pe.v / matmul_golden.py).
EXPECTED_MAX_POSITIVE_ELEMENT = N * INT8_MAX * INT8_MAX

ZERO_MATRIX = np.zeros((N, N), dtype=np.int8)
MAX_POSITIVE_MATRIX = np.full((N, N), INT8_MAX, dtype=np.int8)
ALTERNATING_MATRIX = np.array(
    [[INT8_MAX if (row + col) % 2 == 0 else INT8_MIN for col in range(N)] for row in range(N)],
    dtype=np.int8,
)

# Fixed-seed "known but non-trivial" matrices for the two all-zero
# sub-tests, so the all-zero result can only come from the intended
# zero operand, not from a coincidentally-also-zero partner matrix.
_NONTRIVIAL_A, _NONTRIVIAL_B = generate_random_pair(seed=555)


class BoundaryConditionsTest(uvm_test):
    """Runs all four boundary sub-tests in sequence, in one simulation."""

    def build_phase(self):
        """Register the DUT handle and build the environment."""
        ConfigDB().set(None, "*", "DUT", cocotb.top)
        self.env = ChipTopEnv("env", self)

    async def run_phase(self):
        """Run each of the four sub-tests and assert its expected
        property in addition to the scoreboard's own golden-model
        check (already performed inside InferenceSeq).
        """
        self.raise_objection()
        await start_clock(cocotb.top)
        await initial_reset(cocotb.top)

        await self._sub_test_all_zero_weights()
        await self._sub_test_all_zero_activations()
        await self._sub_test_max_positive()
        await self._sub_test_alternating_sign()

        assert self.env.scoreboard.pass_count == 4, (
            f"expected scoreboard.pass_count == 4, got {self.env.scoreboard.pass_count}"
        )
        assert self.env.scoreboard.fail_count == 0

        self.logger.info("test_boundary_conditions: PASSED -- all 4 sub-tests match golden")
        self.drop_objection()

    async def _read_output_bram(self):
        """Backdoor-read output_bram's full (N, N) INT32 contents.

        Returns:
            (N, N) numpy int32 array of the current output_bram
            contents.
        """
        dut = cocotb.top
        result = np.zeros((N, N), dtype=np.int32)
        for row in range(N):
            for col in range(N):
                result[row][col] = int(
                    dut.u_output_bram.mem[row * N + col].value.signed_integer
                )
        return result

    async def _sub_test_all_zero_weights(self):
        """Test 1: all-zero weights -> output must be all-zero
        regardless of (non-trivial) activations.
        """
        seq = InferenceSeq("bc_zero_weights_seq", self.env, ZERO_MATRIX, _NONTRIVIAL_A)
        await seq.start()
        output = await self._read_output_bram()
        assert np.all(output == 0), (
            f"all-zero weights did not produce an all-zero output: {output}"
        )

    async def _sub_test_all_zero_activations(self):
        """Test 2: all-zero activations -> output must be all-zero
        regardless of (non-trivial) weights.
        """
        seq = InferenceSeq("bc_zero_activations_seq", self.env, _NONTRIVIAL_B, ZERO_MATRIX)
        await seq.start()
        output = await self._read_output_bram()
        assert np.all(output == 0), (
            f"all-zero activations did not produce an all-zero output: {output}"
        )

    async def _sub_test_max_positive(self):
        """Test 3: max-positive weights x max-positive activations ->
        every element must equal N*127*127 with no overflow/wraparound.
        """
        seq = InferenceSeq(
            "bc_max_positive_seq", self.env, MAX_POSITIVE_MATRIX, MAX_POSITIVE_MATRIX
        )
        await seq.start()
        output = await self._read_output_bram()
        assert np.all(output == EXPECTED_MAX_POSITIVE_ELEMENT), (
            f"max-positive x max-positive expected every element == "
            f"{EXPECTED_MAX_POSITIVE_ELEMENT}, got: {output}"
        )

    async def _sub_test_alternating_sign(self):
        """Test 4: alternating +127/-128 checkerboard on both operands
        -- stresses accumulator sign extension; correctness is verified
        by InferenceSeq's own scoreboard check against matmul_golden.
        """
        seq = InferenceSeq(
            "bc_alternating_seq", self.env, ALTERNATING_MATRIX, ALTERNATING_MATRIX
        )
        await seq.start()


@cocotb.test()
async def test_boundary_conditions(dut):
    """Four boundary/corner-case matrix patterns, each checked against
    matmul_golden and (for the zero cases) an explicit all-zero
    assertion.
    """
    await uvm_root().run_test("BoundaryConditionsTest")
