"""axi_master_item.py -- sequence item for generic AXI4-Lite master
transactions driven onto chip_top's M0 port.

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
from pyuvm import uvm_sequence_item

VALID_BURST_LENGTHS = (1, 2, 4, 8, 16)
ADDR_ALIGNMENT_BYTES = 4


class AXIMasterItem(uvm_sequence_item):
    """A single AXI4-Lite master request, optionally expanded into a
    short burst of consecutive single-beat transactions.

    DOCUMENTED SIMPLIFICATION: chip_top's M0 port is AXI4-Lite (one
    beat per handshake, no AWLEN/ARLEN burst signalling in the RTL --
    see axi_crossbar.v / csr_block.v). `burst_len` is modelled here for
    coverage/realism (dma_transfer_cg.cp_burst_len in
    functional_coverage.py) and is honoured by AXIMasterDriver by
    issuing `burst_len` consecutive single-beat AXI4-Lite transactions
    at incrementing 4-byte-aligned addresses, rather than by a native
    burst protocol the DUT does not implement.

    Attributes:
        addr: target byte address (32-bit), must be 4-byte aligned.
        data: write data (32-bit); ignored for reads.
        strb: byte write-strobe (4-bit); ignored for reads.
        is_write: True for a write transaction, False for a read.
        burst_len: number of consecutive beats, one of
            VALID_BURST_LENGTHS.
        resp: 2-bit AXI response code, filled in by the driver/monitor
            after the transaction completes (0 = OKAY).
        rdata: for reads, the data returned by the DUT (filled in by
            the driver after completion); unused for writes.
    """

    def __init__(self, name, addr=0, data=0, strb=0xF, is_write=True,
                 burst_len=1):
        """Construct an AXIMasterItem.

        Args:
            name: pyuvm sequence item name.
            addr: target byte address (must be 4-byte aligned).
            data: write data.
            strb: byte write-strobe.
            is_write: True for write, False for read.
            burst_len: number of consecutive beats (must be a member of
                VALID_BURST_LENGTHS).

        Raises:
            ValueError: if addr is not 4-byte aligned or burst_len is
                not one of VALID_BURST_LENGTHS.
        """
        super().__init__(name)
        if addr % ADDR_ALIGNMENT_BYTES != 0:
            raise ValueError(
                f"AXIMasterItem addr {addr:#x} is not "
                f"{ADDR_ALIGNMENT_BYTES}-byte aligned"
            )
        if burst_len not in VALID_BURST_LENGTHS:
            raise ValueError(
                f"AXIMasterItem burst_len {burst_len} not in {VALID_BURST_LENGTHS}"
            )
        self.addr = addr
        self.data = data
        self.strb = strb
        self.is_write = is_write
        self.burst_len = burst_len
        self.resp = 0
        self.rdata = 0

    def __str__(self):
        """Return a concise, human-readable summary for log messages."""
        kind = "WR" if self.is_write else "RD"
        return (
            f"AXIMasterItem({kind} addr={self.addr:#06x} "
            f"data={self.data:#010x} burst_len={self.burst_len} "
            f"resp={self.resp})"
        )
