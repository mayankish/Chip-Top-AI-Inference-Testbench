"""chip_top_env.py -- top-level pyuvm environment for the P2 chip-top
AI inference SOC testbench.

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
from pyuvm import ConfigDB, uvm_env

from tb.agents.axi_master_agent import AXIMasterAgent
from tb.agents.axis_monitor_agent import AXISMonitorAgent
from tb.agents.csr_agent import CSRAgent
from tb.scoreboard.inference_scoreboard import InferenceScoreboard


class ChipTopEnv(uvm_env):
    """Instantiates and wires together every agent and the scoreboard
    for chip_top verification.

    Component hierarchy:
        env
        |-- csr_agent (active) -- drives/monitors M0 for all named-
        |     register access; every one of the six required tests
        |     uses this agent exclusively for bus traffic
        |-- axi_master_agent (active, but idle in practice) -- generic
        |     AXI4-Lite master capability on the same M0 port, used
        |     only by sequences/stress_seq.py to exercise
        |     dma_transfer_cg.cp_burst_len's non-default bins (never
        |     concurrently with csr_agent -- see AXIMasterSequencer's
        |     docstring)
        |-- axis_monitor_agent (passive) -- watches the internal
        |     axi4s_dma -> chip_top AXI4-Stream link
        |-- scoreboard -- subscribes to axis_monitor_agent's and
              csr_agent's analysis ports for bookkeeping, and exposes
              check_inference() for tests to call directly after each
              completed inference (see InferenceScoreboard's docstring)
    """

    def build_phase(self):
        """Fetch the DUT handle and instantiate every child component."""
        self.dut = ConfigDB().get(self, "", "DUT")
        self.csr_agent = CSRAgent("csr_agent", self)
        self.axi_master_agent = AXIMasterAgent("axi_master_agent", self)
        self.axis_monitor_agent = AXISMonitorAgent("axis_monitor_agent", self)
        self.scoreboard = InferenceScoreboard("scoreboard", self)

    def connect_phase(self):
        """Wire both monitors' analysis ports into the scoreboard's
        subscriber forwarders.
        """
        self.axis_monitor_agent.ap.connect(self.scoreboard.axis_sub.analysis_export)
        self.csr_agent.monitor.ap.connect(self.scoreboard.csr_sub.analysis_export)
