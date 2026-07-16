"""inference_scoreboard.py -- reference-model scoreboard for the P2
chip-top AI inference SOC.

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
from pyuvm import ConfigDB, UVMFatalError, uvm_component, uvm_subscriber

from tb.golden import matmul_golden

MATRIX_DIM = matmul_golden.MATRIX_DIM


class _AXISStreamSubscriber(uvm_subscriber):
    """Forwards AXISStreamItem transactions from AXISMonitorAgent to the
    scoreboard's on_axis_item() -- see InferenceScoreboard's docstring
    for why this is a thin forwarder rather than doing anything itself.
    """

    def start_of_simulation_phase(self):
        """Look up the parent scoreboard via ConfigDB."""
        self.scoreboard = ConfigDB().get(self, "", "SCOREBOARD")

    def write(self, item):
        """Forward one AXISStreamItem to the scoreboard.

        Args:
            item: the AXISStreamItem published by AXISMonitorAgent.
        """
        self.scoreboard.on_axis_item(item)


class _CSRSubscriber(uvm_subscriber):
    """Forwards CSRItem transactions from CSRAgent's monitor to the
    scoreboard's on_csr_item().
    """

    def start_of_simulation_phase(self):
        """Look up the parent scoreboard via ConfigDB."""
        self.scoreboard = ConfigDB().get(self, "", "SCOREBOARD")

    def write(self, item):
        """Forward one CSRItem to the scoreboard.

        Args:
            item: the CSRItem published by CSRAgent's monitor.
        """
        self.scoreboard.on_csr_item(item)


class InferenceScoreboard(uvm_component):
    """Reference-model scoreboard: on each completed inference, reads
    output_bram via backdoor, computes the expected result with
    matmul_golden.compute(), and compares element-by-element.

    Subscribes to axis_monitor_agent's and csr_agent's analysis ports
    (via the two small uvm_subscriber forwarders above) purely for
    DMA-transfer-count and CSR-transaction-count bookkeeping
    (on_axis_item / on_csr_item below) -- the actual matmul-correctness
    check (check_inference()) is invoked DIRECTLY by each test right
    after it observes STATUS.inference_done via
    csr_agent.poll_until(), since "an inference just completed" is a
    test-level event with no natural single-signal edge for a monitor
    to key off of on its own (the same active-check-driven-by-an-
    explicit-call pattern used for P5's HWFWMonitor, adapted here to be
    test-invoked rather than monitor-invoked because this SOC's
    completion signal is a polled CSR bit, not an edge-triggered
    interrupt line).
    """

    def build_phase(self):
        """Fetch the DUT handle, create both subscriber forwarders, and
        initialize pass/fail statistics.
        """
        self.dut = ConfigDB().get(self, "", "DUT")
        self.axis_sub = _AXISStreamSubscriber("axis_sub", self)
        self.csr_sub = _CSRSubscriber("csr_sub", self)
        ConfigDB().set(None, "*", "SCOREBOARD", self)

        self.pass_count = 0
        self.fail_count = 0
        self.max_abs_error = 0
        self.failures = []

        self.dma_transfers_seen = 0
        self.dma_beats_seen = 0
        self.csr_transactions_seen = 0

    def on_axis_item(self, item):
        """Update DMA-transfer bookkeeping from one observed stream beat.

        Args:
            item: an AXISStreamItem published by AXISMonitorAgent.
        """
        self.dma_beats_seen += 1
        if item.tlast:
            self.dma_transfers_seen += 1

    def on_csr_item(self, item):
        """Update CSR-transaction bookkeeping from one observed CSR
        access.

        Args:
            item: a CSRItem published by CSRAgent's monitor.
        """
        self.csr_transactions_seen += 1

    async def check_inference(self, weights, activations):
        """Check the most recently completed inference's output_bram
        contents against matmul_golden.compute(weights, activations).

        Args:
            weights: the (MATRIX_DIM, MATRIX_DIM) int8 numpy array of
                weights used for this inference.
            activations: the (MATRIX_DIM, MATRIX_DIM) int8 numpy array
                of activations used for this inference.

        Returns:
            True (the check always either passes or raises -- the
            return value exists so call sites can write
            `assert await scoreboard.check_inference(...)` if desired).

        Raises:
            UVMFatalError: if any of the MATRIX_DIM*MATRIX_DIM output
                elements do not exactly match the golden model. Also
                bumps csr_block's ERROR_COUNT register via hierarchical
                backdoor (the spec's documented mechanism for that
                register, since chip_top.v ties its AXI-facing
                error_count_bump port to 0 -- see chip_top.v /
                csr_block.v headers) before raising.
        """
        expected = matmul_golden.compute(weights, activations)
        mismatches = []

        for row in range(MATRIX_DIM):
            for col in range(MATRIX_DIM):
                flat_index = row * MATRIX_DIM + col
                got = int(self.dut.u_output_bram.mem[flat_index].value.signed_integer)
                exp = int(expected[row][col])
                if got != exp:
                    mismatches.append((row, col, got, exp))
                    self.max_abs_error = max(self.max_abs_error, abs(got - exp))

        if mismatches:
            self.fail_count += 1
            self.failures.append(mismatches)
            self._bump_error_count()
            self.logger.error(
                f"inference_scoreboard: {len(mismatches)}/{MATRIX_DIM * MATRIX_DIM} "
                f"element(s) mismatched (row, col, got, expected): {mismatches}"
            )
            raise UVMFatalError(
                f"inference_scoreboard: output_bram does not match matmul_golden "
                f"for {len(mismatches)} element(s): {mismatches[:8]}"
                + (" ..." if len(mismatches) > 8 else "")
            )

        self.pass_count += 1
        return True

    def _bump_error_count(self):
        """Increment csr_block's ERROR_COUNT register via hierarchical
        backdoor (see check_inference()'s docstring).
        """
        current = int(self.dut.u_csr_block.error_count_reg.value)
        self.dut.u_csr_block.error_count_reg.value = current + 1

    def report(self):
        """Print and return a summary of every check this scoreboard
        has performed so far.

        Returns:
            Dict with keys pass_count, fail_count, max_abs_error,
            dma_transfers_seen, csr_transactions_seen.
        """
        summary = {
            "pass_count": self.pass_count,
            "fail_count": self.fail_count,
            "max_abs_error": self.max_abs_error,
            "dma_transfers_seen": self.dma_transfers_seen,
            "csr_transactions_seen": self.csr_transactions_seen,
        }
        print("=" * 72)
        print("INFERENCE SCOREBOARD REPORT")
        print("=" * 72)
        for key, value in summary.items():
            print(f"{key:25s} {value}")
        print("=" * 72)
        return summary
