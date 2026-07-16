"""axi_master_agent.py -- active UVM agent (driver + monitor +
sequencer) driving/observing chip_top's M0 generic AXI4-Lite master
port.

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.1
"""
from cocotb.triggers import RisingEdge
from pyuvm import (
    ConfigDB,
    uvm_agent,
    uvm_analysis_port,
    uvm_component,
    uvm_driver,
    uvm_sequencer,
)

from tb import DEFAULT_POLL_TIMEOUT_CYCLES, safe_int
from tb.seq_items.axi_master_item import AXIMasterItem

ADDR_INCREMENT_BYTES = 4
OKAY_RESP = 0


class AXIMasterSequencer(uvm_sequencer):
    """Standard pyuvm sequencer feeding AXIMasterItem to AXIMasterDriver.

    NOTE ON USAGE: none of the six required tests in tb/tests/ send
    sequences through this sequencer directly -- they all go through
    csr_agent's higher-level, register-name-based API (see
    csr_agent.py), which drives chip_top's M0 pins independently and
    directly rather than being layered on top of this agent (a
    pragmatic simplification documented in csr_agent.py's header).
    AXIMasterDriver therefore sits idle (blocked on
    get_next_item()) unless a test or sequence explicitly targets this
    sequencer -- see sequences/stress_seq.py (via
    base_sequence.fill_dma_burst_len_coverage), which exercises
    coverage through direct DMA descriptor writes rather than through
    this sequencer either; nothing in this project currently sends an
    AXIMasterItem through AXIMasterSequencer, which is kept for
    architectural completeness matching the spec's file list.
    """


class AXIMasterDriver(uvm_driver):
    """Drives AXIMasterItem transactions onto chip_top's M0 AXI4-Lite
    port, cycle-accurately, honouring burst_len by issuing that many
    consecutive single-beat AXI4-Lite transactions (see
    AXIMasterItem's docstring for why: chip_top's RTL is AXI4-Lite,
    with no native burst support).
    """

    def build_phase(self):
        """Fetch the DUT handle published by the environment."""
        self.dut = ConfigDB().get(self, "", "DUT")

    async def run_phase(self):
        """Continuously pull items from the sequencer and drive them."""
        while True:
            item = await self.seq_item_port.get_next_item()
            await self._drive_item(item)
            self.seq_item_port.item_done()

    async def _drive_item(self, item):
        """Drive one AXIMasterItem, expanding burst_len into that many
        consecutive single-beat transactions at incrementing addresses.

        Args:
            item: the AXIMasterItem to drive; resp/rdata are updated
                in place with the LAST beat's results.
        """
        addr = item.addr
        for _ in range(item.burst_len):
            if item.is_write:
                item.resp = await self._write_beat(addr, item.data, item.strb)
            else:
                item.rdata, item.resp = await self._read_beat(addr)
            addr += ADDR_INCREMENT_BYTES

    async def _write_beat(self, addr, data, strb):
        """Drive a single AXI4-Lite write beat and return its BRESP.

        Args:
            addr: 32-bit target byte address.
            data: 32-bit write data.
            strb: 4-bit byte write-strobe.

        Returns:
            The 2-bit BRESP value returned by the slave.
        """
        dut = self.dut
        dut.m0_awaddr.value = addr
        dut.m0_awvalid.value = 1
        dut.m0_wdata.value = data
        dut.m0_wstrb.value = strb
        dut.m0_wvalid.value = 1
        dut.m0_bready.value = 0

        aw_done = w_done = False
        for _ in range(DEFAULT_POLL_TIMEOUT_CYCLES):
            await RisingEdge(dut.clk)
            if not aw_done and safe_int(dut.m0_awready) == 1:
                dut.m0_awvalid.value = 0
                aw_done = True
            if not w_done and safe_int(dut.m0_wready) == 1:
                dut.m0_wvalid.value = 0
                w_done = True
            if aw_done and w_done:
                break
        else:
            raise TimeoutError(f"AXIMasterDriver: AW/W handshake timeout at addr={addr:#x}")

        dut.m0_bready.value = 1
        resp = OKAY_RESP
        for _ in range(DEFAULT_POLL_TIMEOUT_CYCLES):
            await RisingEdge(dut.clk)
            if safe_int(dut.m0_bvalid) == 1:
                resp = safe_int(dut.m0_bresp)
                break
        else:
            raise TimeoutError(f"AXIMasterDriver: B handshake timeout at addr={addr:#x}")
        dut.m0_bready.value = 0
        return resp

    async def _read_beat(self, addr):
        """Drive a single AXI4-Lite read beat and return (data, resp).

        Args:
            addr: 32-bit target byte address.

        Returns:
            Tuple of (32-bit read data, 2-bit RRESP).
        """
        dut = self.dut
        dut.m0_araddr.value = addr
        dut.m0_arvalid.value = 1
        dut.m0_rready.value = 0

        for _ in range(DEFAULT_POLL_TIMEOUT_CYCLES):
            await RisingEdge(dut.clk)
            if safe_int(dut.m0_arready) == 1:
                dut.m0_arvalid.value = 0
                break
        else:
            raise TimeoutError(f"AXIMasterDriver: AR handshake timeout at addr={addr:#x}")

        dut.m0_rready.value = 1
        data = 0
        resp = OKAY_RESP
        for _ in range(DEFAULT_POLL_TIMEOUT_CYCLES):
            await RisingEdge(dut.clk)
            if safe_int(dut.m0_rvalid) == 1:
                data = safe_int(dut.m0_rdata)
                resp = safe_int(dut.m0_rresp)
                break
        else:
            raise TimeoutError(f"AXIMasterDriver: R handshake timeout at addr={addr:#x}")
        dut.m0_rready.value = 0
        return data, resp


class AXIMasterMonitor(uvm_component):
    """Passive monitor watching chip_top's M0 port for completed write
    and read transactions, publishing a copy of each on an analysis
    port.

    DOCUMENTED SCOPE: tracks only fully-completed single-beat
    transactions (matching this project's single-outstanding-
    transaction AXI4-Lite slaves -- see csr_block.v/axi4s_dma.v/
    axi_crossbar.v); it does not attempt to model overlapping or
    pipelined outstanding transactions, since none of this DUT's slaves
    support them.
    """

    def build_phase(self):
        """Fetch the DUT handle and create the analysis port."""
        self.dut = ConfigDB().get(self, "", "DUT")
        self.ap = uvm_analysis_port("ap", self)
        self.write_count = 0
        self.read_count = 0

    async def run_phase(self):
        """Watch M0 every cycle, publishing an AXIMasterItem each time a
        write (BVALID&&BREADY) or read (RVALID&&RREADY) completes. Uses
        safe_int() throughout -- see tb/__init__.py's safe_int()
        docstring for the 'x' bit this loop can otherwise hit before
        initial_reset() has run.
        """
        dut = self.dut
        pending_wr_addr = None
        pending_wr_data = None
        pending_rd_addr = None

        while True:
            await RisingEdge(dut.clk)

            if safe_int(dut.m0_awvalid) == 1 and safe_int(dut.m0_awready) == 1:
                pending_wr_addr = safe_int(dut.m0_awaddr)
            if safe_int(dut.m0_wvalid) == 1 and safe_int(dut.m0_wready) == 1:
                pending_wr_data = safe_int(dut.m0_wdata)
            if safe_int(dut.m0_bvalid) == 1 and safe_int(dut.m0_bready) == 1:
                item = AXIMasterItem(
                    "mon_wr_item",
                    addr=pending_wr_addr or 0,
                    data=pending_wr_data or 0,
                    is_write=True,
                )
                item.resp = safe_int(dut.m0_bresp)
                self.write_count += 1
                self.ap.write(item)

            if safe_int(dut.m0_arvalid) == 1 and safe_int(dut.m0_arready) == 1:
                pending_rd_addr = safe_int(dut.m0_araddr)
            if safe_int(dut.m0_rvalid) == 1 and safe_int(dut.m0_rready) == 1:
                item = AXIMasterItem(
                    "mon_rd_item",
                    addr=pending_rd_addr or 0,
                    is_write=False,
                )
                item.rdata = safe_int(dut.m0_rdata)
                item.resp = safe_int(dut.m0_rresp)
                self.read_count += 1
                self.ap.write(item)


class AXIMasterAgent(uvm_agent):
    """Groups AXIMasterSequencer + AXIMasterDriver + AXIMasterMonitor
    and publishes the sequencer handle via ConfigDB so any coverage-
    focused sequence can reach it without a direct Python reference.
    """

    def build_phase(self):
        """Instantiate and wire the sequencer, driver, and monitor."""
        self.sqr = AXIMasterSequencer("sqr", self)
        self.driver = AXIMasterDriver("driver", self)
        self.monitor = AXIMasterMonitor("monitor", self)
        ConfigDB().set(None, "*", "AXI_MASTER_SQR", self.sqr)

    def connect_phase(self):
        """Connect the driver's seq_item_port to the sequencer."""
        self.driver.seq_item_port.connect(self.sqr.seq_item_export)
