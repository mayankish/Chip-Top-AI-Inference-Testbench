"""axis_monitor_agent.py -- passive UVM agent watching the internal
axi4s_dma -> chip_top AXI4-Stream link.

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.1
"""
from cocotb.triggers import RisingEdge
from pyuvm import ConfigDB, uvm_analysis_port, uvm_component

from tb import safe_int
from tb.seq_items.axis_stream_item import AXISStreamItem


class AXISMonitorAgent(uvm_component):
    """Passive-only monitor of the internal AXI4-Stream link between
    axi4s_dma and chip_top's stream router/accumulator.

    DOCUMENTED ACCESS PATH: dma_tdata/tvalid/tready/tlast/tkeep are
    internal wires of chip_top.v (connecting u_axi4s_dma's stream
    output to chip_top's own accumulator), not top-level ports -- but
    since they are declared at chip_top's own scope (not inside a
    sub-instance), cocotb can reach them directly as
    dut.dma_tvalid / dut.dma_tdata / etc., exactly like any other
    internal signal accessed by backdoor throughout this project.

    Tracks beats per transfer, TLAST correctness, and backpressure
    events (cycles where TVALID was high but TREADY was low). In this
    project TREADY is tied permanently high in chip_top.v (see its
    header), so backpressure_events is expected to stay 0 -- it is
    still counted for completeness/documentation, matching the spec's
    "Tracks: beats per transfer, backpressure events, TLAST
    correctness" requirement literally.
    """

    def build_phase(self):
        """Fetch the DUT handle and create the analysis port."""
        self.dut = ConfigDB().get(self, "", "DUT")
        self.ap = uvm_analysis_port("ap", self)
        self.beats_observed = 0
        self.transfers_observed = 0
        self.backpressure_events = 0
        self.tlast_beat_counts = []

    async def run_phase(self):
        """Watch the internal stream every cycle, publishing one
        AXISStreamItem per beat and tallying per-transfer statistics.
        Uses safe_int() throughout -- see tb/__init__.py's safe_int()
        docstring for the 'x' bit this loop can otherwise hit before
        initial_reset() has run.
        """
        dut = self.dut
        beat_in_transfer = 0
        transfer_id = 0

        while True:
            await RisingEdge(dut.clk)

            if safe_int(dut.dma_tvalid) != 1:
                continue

            if safe_int(dut.dma_tready) != 1:
                self.backpressure_events += 1

            beat_in_transfer += 1
            tlast = bool(safe_int(dut.dma_tlast))

            item = AXISStreamItem(
                "axis_mon_item",
                tdata=safe_int(dut.dma_tdata),
                tkeep=safe_int(dut.dma_tkeep),
                tlast=tlast,
                beat_count=beat_in_transfer,
                transfer_id=transfer_id,
            )
            self.beats_observed += 1
            self.ap.write(item)

            if tlast:
                self.tlast_beat_counts.append(beat_in_transfer)
                self.transfers_observed += 1
                transfer_id += 1
                beat_in_transfer = 0
