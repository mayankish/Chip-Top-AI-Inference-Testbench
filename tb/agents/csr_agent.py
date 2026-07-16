"""csr_agent.py -- active UVM agent for register-name-based CSR access
to chip_top's csr_block (reached through the crossbar's M0 port).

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

from tb import (
    DEFAULT_POLL_TIMEOUT_CYCLES,
    REG_CTRL,
    REG_ERROR_COUNT,
    REG_INFER_COUNT,
    REG_INTERRUPT_EN,
    REG_MATRIX_DIM,
    REG_STATUS,
    safe_int,
)
from tb.seq_items.csr_item import CSRItem

REG_ADDR_MAP = {
    "CTRL": REG_CTRL,
    "STATUS": REG_STATUS,
    "MATRIX_DIM": REG_MATRIX_DIM,
    "INFER_COUNT": REG_INFER_COUNT,
    "ERROR_COUNT": REG_ERROR_COUNT,
    "INTERRUPT_EN": REG_INTERRUPT_EN,
}

OKAY_RESP = 0


class CSRSequencer(uvm_sequencer):
    """Standard pyuvm sequencer feeding CSRItem to CSRDriver.

    Provided for architectural completeness / any test that prefers
    the formal UVM sequence-item flow (`item = CSRItem(...); await
    item.start(env.csr_agent.sqr)`-style usage patterns). In practice
    every test in tb/tests/ instead calls CSRAgent's ergonomic
    write_reg()/read_reg()/poll_until() coroutines directly, which call
    straight into CSRDriver's raw AXI4-Lite methods without going
    through this sequencer -- documented in CSRAgent's docstring.
    """


class CSRDriver(uvm_driver):
    """Drives named-register CSR reads/writes onto chip_top's M0
    AXI4-Lite port.

    DOCUMENTED SIMPLIFICATION: this driver implements its OWN AXI4-Lite
    write/read handshake (independently of AXIMasterDriver in
    axi_master_agent.py) rather than layering CSRItem through
    AXIMasterAgent's sequencer via a formal layered-sequence. Both
    approaches are legitimate UVM patterns; direct duplication was
    chosen here for simplicity and to keep the two agents' M0 pin
    access unambiguous (see AXIMasterSequencer's docstring: because
    every one of the six required tests drives M0 exclusively through
    CSRAgent, AXIMasterDriver simply never runs, and there is no risk of
    two drivers fighting over the same pins).
    """

    def build_phase(self):
        """Fetch the DUT handle published by the environment."""
        self.dut = ConfigDB().get(self, "", "DUT")

    async def run_phase(self):
        """Continuously pull CSRItems from the sequencer and drive them
        (see class docstring: unused by the six required tests, kept
        for architectural completeness).
        """
        while True:
            item = await self.seq_item_port.get_next_item()
            await self._process_item(item)
            self.seq_item_port.item_done()

    async def _process_item(self, item):
        """Resolve item.reg_name to an address and perform the access.

        Args:
            item: the CSRItem to process; reg_addr/result are updated
                in place.
        """
        item.reg_addr = REG_ADDR_MAP[item.reg_name]
        if item.op == "write":
            await self.write_reg_raw(item.reg_addr, item.value)
        else:
            item.result = await self.read_reg_raw(item.reg_addr)

    async def write_reg_raw(self, addr, data):
        """Drive a single AXI4-Lite write on M0 and return BRESP.

        Args:
            addr: 32-bit target byte address.
            data: 32-bit write data (full-word strobe, 0xF).

        Returns:
            The 2-bit BRESP value returned by csr_block.
        """
        dut = self.dut
        dut.m0_awaddr.value = addr
        dut.m0_awvalid.value = 1
        dut.m0_wdata.value = data
        dut.m0_wstrb.value = 0xF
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
            raise TimeoutError(f"CSRDriver: AW/W handshake timeout at addr={addr:#x}")

        dut.m0_bready.value = 1
        resp = OKAY_RESP
        for _ in range(DEFAULT_POLL_TIMEOUT_CYCLES):
            await RisingEdge(dut.clk)
            if safe_int(dut.m0_bvalid) == 1:
                resp = safe_int(dut.m0_bresp)
                break
        else:
            raise TimeoutError(f"CSRDriver: B handshake timeout at addr={addr:#x}")
        dut.m0_bready.value = 0
        return resp

    async def read_reg_raw(self, addr):
        """Drive a single AXI4-Lite read on M0 and return the data.

        Args:
            addr: 32-bit target byte address.

        Returns:
            The 32-bit value read back from csr_block.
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
            raise TimeoutError(f"CSRDriver: AR handshake timeout at addr={addr:#x}")

        dut.m0_rready.value = 1
        data = 0
        for _ in range(DEFAULT_POLL_TIMEOUT_CYCLES):
            await RisingEdge(dut.clk)
            if safe_int(dut.m0_rvalid) == 1:
                data = safe_int(dut.m0_rdata)
                break
        else:
            raise TimeoutError(f"CSRDriver: R handshake timeout at addr={addr:#x}")
        dut.m0_rready.value = 0
        return data


class CSRMonitor(uvm_component):
    """Passive monitor logging every completed CSR transaction on M0,
    decoding addresses back to register names for readable logs.
    """

    def build_phase(self):
        """Fetch the DUT handle and create the analysis port."""
        self.dut = ConfigDB().get(self, "", "DUT")
        self.ap = uvm_analysis_port("ap", self)
        self.addr_to_name = {v: k for k, v in REG_ADDR_MAP.items()}
        self.transaction_count = 0

    async def run_phase(self):
        """Watch M0 every cycle and publish/log each completed CSR
        write or read transaction. Uses safe_int() throughout since
        this loop starts before initial_reset() has driven anything,
        so signals may briefly read as 'x' (see tb/__init__.py's
        safe_int() docstring for the bug this fixes).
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
                name = self.addr_to_name.get(pending_wr_addr, f"UNKNOWN({pending_wr_addr})")
                item = CSRItem("mon_wr", reg_name=name, value=pending_wr_data or 0, op="write")
                item.reg_addr = pending_wr_addr
                self.transaction_count += 1
                self.ap.write(item)
                self.logger.debug(f"CSR WRITE {name} <= {(pending_wr_data or 0):#010x}")

            if safe_int(dut.m0_arvalid) == 1 and safe_int(dut.m0_arready) == 1:
                pending_rd_addr = safe_int(dut.m0_araddr)
            if safe_int(dut.m0_rvalid) == 1 and safe_int(dut.m0_rready) == 1:
                name = self.addr_to_name.get(pending_rd_addr, f"UNKNOWN({pending_rd_addr})")
                rdata = safe_int(dut.m0_rdata)
                item = CSRItem("mon_rd", reg_name=name, op="read")
                item.reg_addr = pending_rd_addr
                item.result = rdata
                self.transaction_count += 1
                self.ap.write(item)
                self.logger.debug(f"CSR READ  {name} => {rdata:#010x}")


class CSRAgent(uvm_agent):
    """Groups CSRSequencer + CSRDriver + CSRMonitor, and exposes
    ergonomic register-name-based coroutines that every test in
    tb/tests/ actually calls:

        await env.csr_agent.write_reg("CTRL", 1)
        value = await env.csr_agent.read_reg("STATUS")
        await env.csr_agent.poll_until("STATUS", expected_value=1,
                                        mask=1)

    These call directly into CSRDriver's raw AXI4-Lite methods (see
    CSRDriver's docstring for why the sequencer/get_next_item path is
    not used here).
    """

    def build_phase(self):
        """Instantiate and wire the sequencer, driver, and monitor."""
        self.sqr = CSRSequencer("sqr", self)
        self.driver = CSRDriver("driver", self)
        self.monitor = CSRMonitor("monitor", self)
        ConfigDB().set(None, "*", "CSR_SQR", self.sqr)

    def connect_phase(self):
        """Connect the driver's seq_item_port to the sequencer."""
        self.driver.seq_item_port.connect(self.sqr.seq_item_export)

    async def write_reg(self, reg_name, value):
        """Write value to the named register.

        Args:
            reg_name: one of REG_ADDR_MAP's keys (CTRL, STATUS,
                MATRIX_DIM, INFER_COUNT, ERROR_COUNT, INTERRUPT_EN).
            value: 32-bit value to write.

        Returns:
            The 2-bit BRESP returned by csr_block (0 == OKAY).
        """
        return await self.driver.write_reg_raw(REG_ADDR_MAP[reg_name], value)

    async def read_reg(self, reg_name):
        """Read and return the current value of the named register.

        Args:
            reg_name: one of REG_ADDR_MAP's keys.

        Returns:
            The 32-bit value read back from csr_block.
        """
        return await self.driver.read_reg_raw(REG_ADDR_MAP[reg_name])

    async def poll_until(self, reg_name, expected_value,
                          timeout_cycles=DEFAULT_POLL_TIMEOUT_CYCLES,
                          mask=0xFFFFFFFF):
        """Poll the named register once per clock cycle until
        (value & mask) == (expected_value & mask).

        Args:
            reg_name: one of REG_ADDR_MAP's keys.
            expected_value: value being waited for (compared under
                mask).
            timeout_cycles: maximum clock cycles to wait before
                raising TimeoutError.
            mask: bitmask applied to both the read value and
                expected_value before comparing -- pass e.g.
                mask=(1 << 2) to wait for a single STATUS bit rather
                than an exact whole-register match.

        Returns:
            The final 32-bit value read (already satisfying the
            condition).

        Raises:
            TimeoutError: if the condition is not met within
                timeout_cycles cycles.
        """
        dut = self.driver.dut
        for _ in range(timeout_cycles):
            await RisingEdge(dut.clk)
            value = await self.driver.read_reg_raw(REG_ADDR_MAP[reg_name])
            if (value & mask) == (expected_value & mask):
                return value
        raise TimeoutError(
            f"poll_until({reg_name}, expected={expected_value:#x}, mask={mask:#x}) "
            f"timed out after {timeout_cycles} cycles"
        )
