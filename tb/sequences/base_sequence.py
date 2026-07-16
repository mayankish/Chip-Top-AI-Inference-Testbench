"""base_sequence.py -- shared DMA/CSR orchestration helpers and the
common virtual-sequence base class every other sequence in this
directory builds on.

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
import numpy as np
from cocotb.triggers import RisingEdge
from pyuvm import uvm_sequence

from tb import (
    DEFAULT_POLL_TIMEOUT_CYCLES,
    DMA_REG_CTRL,
    DMA_REG_DSTSEL,
    DMA_REG_SRCADDR,
    DMA_REG_XFERLEN,
    DST_SEL_ACTIVATION,
    DST_SEL_WEIGHT,
    N,
    STATUS_DMA_DONE_BIT,
    STATUS_INFERENCE_DONE_BIT,
    STATUS_WEIGHT_LOADED_BIT,
)
from tb.coverage import functional_coverage as fc

DMA_SRC_ADDR = 0  # every load in this project uses a single fixed
                   # backdoor-loaded source region (see
                   # axi4s_dma.v's header: no external DDR model in
                   # scope), so src_addr is always 0.


async def axi_write(dut, prefix, addr, data, strb=0xF,
                     timeout=DEFAULT_POLL_TIMEOUT_CYCLES):
    """Drive one AXI4-Lite write on a `{prefix}_*` port group (e.g.
    prefix="dma" drives dma_awaddr/dma_wdata/.../dma_bready).

    Used specifically for axi4s_dma's dedicated descriptor-programming
    port (dma_*), which none of the three spec'd agents drive (csr_agent
    and axi_master_agent both target chip_top's M0 port only) -- kept
    here as a small, generic, reusable helper rather than a fourth
    formal agent, since the spec's file list names exactly three
    agents.

    Args:
        dut: the cocotb top-level handle (chip_top).
        prefix: port group prefix, e.g. "dma".
        addr: target byte address.
        data: 32-bit write data.
        strb: 4-bit byte write-strobe.
        timeout: maximum clock cycles to wait for each handshake phase.

    Returns:
        The 2-bit BRESP value returned by the slave.

    Raises:
        TimeoutError: if either handshake phase does not complete
            within `timeout` cycles.
    """
    aw_addr = getattr(dut, f"{prefix}_awaddr")
    aw_valid = getattr(dut, f"{prefix}_awvalid")
    aw_ready = getattr(dut, f"{prefix}_awready")
    w_data = getattr(dut, f"{prefix}_wdata")
    w_strb = getattr(dut, f"{prefix}_wstrb")
    w_valid = getattr(dut, f"{prefix}_wvalid")
    w_ready = getattr(dut, f"{prefix}_wready")
    b_valid = getattr(dut, f"{prefix}_bvalid")
    b_ready = getattr(dut, f"{prefix}_bready")

    aw_addr.value = addr
    aw_valid.value = 1
    w_data.value = data
    w_strb.value = strb
    w_valid.value = 1
    b_ready.value = 0

    aw_done = w_done = False
    for _ in range(timeout):
        await RisingEdge(dut.clk)
        if not aw_done and int(aw_ready.value) == 1:
            aw_valid.value = 0
            aw_done = True
        if not w_done and int(w_ready.value) == 1:
            w_valid.value = 0
            w_done = True
        if aw_done and w_done:
            break
    else:
        raise TimeoutError(f"axi_write({prefix}, addr={addr:#x}) AW/W handshake timeout")

    b_ready.value = 1
    resp = 0
    for _ in range(timeout):
        await RisingEdge(dut.clk)
        if int(b_valid.value) == 1:
            resp = int(getattr(dut, f"{prefix}_bresp").value)
            break
    else:
        raise TimeoutError(f"axi_write({prefix}, addr={addr:#x}) B handshake timeout")
    b_ready.value = 0
    return resp


async def backdoor_load_dma_source(dut, matrix):
    """Backdoor-write an (N, N) int8 matrix into axi4s_dma's internal
    source memory, row-major (row i -> mem[i], matching
    weight_loader.v's expected flat layout -- see chip_top.v's header).

    Args:
        dut: the cocotb top-level handle (chip_top).
        matrix: (N, N) numpy array (any integer dtype) to load; each
            element is masked to its low 8 bits when packed.
    """
    for row_idx in range(N):
        word = 0
        for col_idx in range(N):
            byte_val = int(matrix[row_idx][col_idx]) & 0xFF
            word |= byte_val << (8 * col_idx)
        dut.u_axi4s_dma.mem[row_idx].value = word


async def start_dma_transfer(dut, dst_sel, xfer_len=N):
    """Program axi4s_dma's descriptor and pulse CTRL.start.

    Args:
        dut: the cocotb top-level handle (chip_top).
        dst_sel: DST_SEL_WEIGHT, DST_SEL_ACTIVATION, or
            DST_SEL_READBACK.
        xfer_len: number of 64-bit beats to transfer (N for a full
            8x8 INT8 matrix, since each beat carries one row).
    """
    await axi_write(dut, "dma", DMA_REG_SRCADDR, DMA_SRC_ADDR)
    await axi_write(dut, "dma", DMA_REG_XFERLEN, xfer_len)
    await axi_write(dut, "dma", DMA_REG_DSTSEL, dst_sel)
    await axi_write(dut, "dma", DMA_REG_CTRL, 1)
    fc.sample_dma_transfer(xfer_len, dst_sel)


async def load_weights(env, weights):
    """Backdoor-load, DMA-transfer (DST_SEL_WEIGHT), and wait for
    STATUS.weight_loaded -- the autonomous weight-load path (see
    chip_top.v's header: no CTRL.start_inference needed for this step).

    Args:
        env: the ChipTopEnv instance (needs env.dut, env.csr_agent).
        weights: (N, N) int8 numpy array.
    """
    await backdoor_load_dma_source(env.dut, weights)
    await start_dma_transfer(env.dut, DST_SEL_WEIGHT)
    await env.csr_agent.poll_until(
        "STATUS", 1 << STATUS_WEIGHT_LOADED_BIT, mask=1 << STATUS_WEIGHT_LOADED_BIT
    )


async def load_activations(env, activations):
    """Backdoor-load, DMA-transfer (DST_SEL_ACTIVATION), and wait for
    STATUS.dma_done -- fills the activation holding register only;
    CTRL.start_inference is required separately to feed it to the
    array (see trigger_and_wait_inference()).

    Args:
        env: the ChipTopEnv instance.
        activations: (N, N) int8 numpy array.
    """
    await backdoor_load_dma_source(env.dut, activations)
    await start_dma_transfer(env.dut, DST_SEL_ACTIVATION)
    await env.csr_agent.poll_until(
        "STATUS", 1 << STATUS_DMA_DONE_BIT, mask=1 << STATUS_DMA_DONE_BIT
    )


async def trigger_and_wait_inference(env, timeout_cycles=DEFAULT_POLL_TIMEOUT_CYCLES):
    """Write CTRL.start_inference and wait for STATUS.inference_done.

    Args:
        env: the ChipTopEnv instance.
        timeout_cycles: maximum cycles to wait for completion.
    """
    await env.csr_agent.write_reg("CTRL", 1)
    await env.csr_agent.poll_until(
        "STATUS",
        1 << STATUS_INFERENCE_DONE_BIT,
        mask=1 << STATUS_INFERENCE_DONE_BIT,
        timeout_cycles=timeout_cycles,
    )


def sample_matrix_pattern_coverage(weights, activations):
    """Sample every (weight, activation) element pair of a matrix pair
    into matrix_pattern_cg, using each element's raw unsigned byte
    pattern (see functional_coverage._classify_byte_range's docstring
    for why).

    Args:
        weights: (N, N) int8 numpy array.
        activations: (N, N) int8 numpy array.
    """
    for row_idx in range(N):
        for col_idx in range(N):
            w_byte = int(weights[row_idx][col_idx]) & 0xFF
            a_byte = int(activations[row_idx][col_idx]) & 0xFF
            fc.sample_matrix_pattern(w_byte, a_byte)


async def run_one_inference(env, weights, activations, gap_cycles=0):
    """Run one complete weight-load -> activation-load -> inference ->
    scoreboard-check cycle, sampling every relevant coverage point
    along the way.

    Args:
        env: the ChipTopEnv instance (needs env.dut, env.csr_agent,
            env.scoreboard).
        weights: (N, N) int8 numpy array.
        activations: (N, N) int8 numpy array.
        gap_cycles: idle cycles observed before this inference started
            (for back_to_back_cg.cp_gap_cycles); 0 for a zero-idle-
            cycle back-to-back run.

    Returns:
        The current INFER_COUNT value read back after this inference,
        as an extra sanity cross-check for callers that want it.
    """
    sample_matrix_pattern_coverage(weights, activations)
    fc.sample_gap(gap_cycles)

    await load_weights(env, weights)
    await load_activations(env, activations)
    await trigger_and_wait_inference(env)
    await env.scoreboard.check_inference(weights, activations)

    infer_count = await env.csr_agent.read_reg("INFER_COUNT")
    fc.sample_inference_count(infer_count)
    return infer_count


class ChipTopBaseSequence(uvm_sequence):
    """Common virtual-sequence base class: holds a reference to the
    environment and exposes run_one_inference() as a bound convenience
    method. Subclasses call `await self.body()`-style logic via
    `await seq.start()` (no sequencer argument needed -- see
    pyuvm.uvm_sequence.start()'s signature: seqr defaults to None,
    which is exactly right for a virtual sequence whose body()
    orchestrates env-level actions rather than driving items through
    one specific sequencer).

    DOCUMENTED ARCHITECTURE NOTE: this project's "sequences" are
    virtual sequences (a standard, real UVM pattern for coordinating
    multiple agents/env-level actions) rather than classic single-
    sequencer item-generators, because chip_top's control surface is
    almost entirely CSR-register-based (see csr_agent.py) rather than
    raw-transaction-based -- so a sequencer-mediated item stream would
    add ceremony without adding value here.
    """

    def __init__(self, name, env):
        """Construct the sequence.

        Args:
            name: pyuvm sequence name.
            env: the ChipTopEnv instance this sequence will drive.
        """
        super().__init__(name)
        self.env = env

    async def run_one(self, weights, activations, gap_cycles=0):
        """Convenience wrapper around the module-level
        run_one_inference() bound to this sequence's env.

        Args:
            weights: (N, N) int8 numpy array.
            activations: (N, N) int8 numpy array.
            gap_cycles: idle cycles observed before this inference.

        Returns:
            The INFER_COUNT value read back after this inference.
        """
        return await run_one_inference(self.env, weights, activations, gap_cycles)


async def fill_dma_burst_len_coverage(env):
    """Issue a few harmless DST_SEL_READBACK transfers with non-default
    xfer_len values (1, 2, 4, 16) purely to close
    dma_transfer_cg.cp_burst_len's len1/len2/len4/len16 bins.

    Every FUNCTIONAL weight/activation load in this project uses
    exactly N=8 beats (one full 8x8 INT8 matrix row per beat), so those
    bins never occur naturally. DST_SEL_READBACK is used as the target
    because chip_top.v's stream router treats it as a documented no-op
    (see chip_top.v's header) -- a short or long transfer tagged
    DST_SEL_WEIGHT or DST_SEL_ACTIVATION would instead corrupt
    stream_accum with a partially-filled matrix and must never be used
    for this purpose.

    Args:
        env: the ChipTopEnv instance.
    """
    from tb import DST_SEL_READBACK, STATUS_DMA_DONE_BIT

    for xfer_len in (1, 2, 4, 16):
        await start_dma_transfer(env.dut, DST_SEL_READBACK, xfer_len=xfer_len)
        await env.csr_agent.poll_until(
            "STATUS", 1 << STATUS_DMA_DONE_BIT, mask=1 << STATUS_DMA_DONE_BIT
        )
