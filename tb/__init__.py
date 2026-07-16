"""tb -- top-level testbench package for the P2 chip-top AI inference SOC.

Shared constants (matrix/datapath dimensions, CSR and DMA-descriptor
register maps -- must stay in exact sync with rtl/csr_block.v and
rtl/axi4s_dma.v's register maps) and small reset/clock helpers used by
every test in tb/tests/.

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

# ---------------------------------------------------------------------------
# Datapath dimensions (must match rtl/*.v parameters N=8, DW=8, AW=32)
# ---------------------------------------------------------------------------
N = 8
DW = 8
AW = 32
CLK_PERIOD_NS = 10

# ---------------------------------------------------------------------------
# csr_block.v register map (crossbar S0, base 0x0000 as seen from the M0
# AXI-Lite port -- csr_block itself decodes only the low 8 bits).
# ---------------------------------------------------------------------------
REG_CTRL = 0x00
REG_STATUS = 0x04
REG_MATRIX_DIM = 0x08
REG_INFER_COUNT = 0x0C
REG_ERROR_COUNT = 0x10
REG_INTERRUPT_EN = 0x14

CTRL_START_INFERENCE_BIT = 0
CTRL_SOFT_RESET_BIT = 1
CTRL_DMA_ENABLE_BIT = 2

STATUS_INFERENCE_DONE_BIT = 0
STATUS_DMA_DONE_BIT = 1
STATUS_WEIGHT_LOADED_BIT = 2

# ---------------------------------------------------------------------------
# axi4s_dma.v descriptor register map (dedicated AXI-Lite port, not
# behind the crossbar -- see chip_top.v header).
# ---------------------------------------------------------------------------
DMA_REG_CTRL = 0x00
DMA_REG_SRCADDR = 0x04
DMA_REG_XFERLEN = 0x08
DMA_REG_DSTSEL = 0x0C
DMA_REG_STATUS = 0x10

DST_SEL_WEIGHT = 0
DST_SEL_ACTIVATION = 1
DST_SEL_READBACK = 2

DEFAULT_POLL_TIMEOUT_CYCLES = 1000


async def start_clock(dut, period_ns=CLK_PERIOD_NS):
    """Start the free-running system clock on dut.clk.

    Must be called (and awaited) before initial_reset(), since
    initial_reset() waits on RisingEdge(dut.clk) and will hang forever
    if nothing is driving the clock yet.

    Args:
        dut: the cocotb top-level handle (chip_top).
        period_ns: clock period in nanoseconds.
    """
    cocotb.start_soon(Clock(dut.clk, period_ns, units="ns").start())


async def initial_reset(dut, cycles=5):
    """Drive every chip_top input to a safe idle value, pulse rst_n low
    for `cycles` cycles, then release it -- the standard reset sequence
    every test in tb/tests/ runs before doing anything else.

    Args:
        dut: the cocotb top-level handle (chip_top).
        cycles: number of clock cycles to hold rst_n low.
    """
    dut.rst_n.value = 0

    dut.m0_awvalid.value = 0
    dut.m0_wvalid.value = 0
    dut.m0_bready.value = 0
    dut.m0_arvalid.value = 0
    dut.m0_rready.value = 0

    dut.dma_awvalid.value = 0
    dut.dma_wvalid.value = 0
    dut.dma_bready.value = 0
    dut.dma_arvalid.value = 0
    dut.dma_rready.value = 0

    for _ in range(cycles):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    for _ in range(2):
        await RisingEdge(dut.clk)


def safe_int(signal, default=0):
    """Read a cocotb signal as an int, tolerating 'x'/'z' bits.

    Every passive monitor in this project (CSRMonitor, AXIMasterMonitor,
    AXISMonitorAgent) starts its run_phase loop immediately, before
    initial_reset() has driven the DUT's inputs and before the first
    real clock edge has propagated through combinational logic --
    signals can briefly read as unresolvable 'x' during that window.
    Plain int(signal.value) raises ValueError on any such bit (caught
    by test_weight_load.py failing at 0.00ns the first time two tests
    ran back to back in one simulation and a monitor's very first
    RisingEdge sample hit 'x'); this helper returns `default` instead.

    Args:
        signal: a cocotb signal handle (has a .value with a
            .binstr-compatible BinaryValue).
        default: value to return if signal.value contains any
            unresolvable bit.

    Returns:
        int(signal.value), or `default` if that value is not
        resolvable.
    """
    try:
        return int(signal.value)
    except ValueError:
        return default
