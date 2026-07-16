"""axis_stream_item.py -- sequence/monitor item representing a single
AXI4-Stream beat observed on the internal DMA-to-array stream.

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
from pyuvm import uvm_sequence_item

TDATA_WIDTH_BITS = 64
TKEEP_WIDTH_BITS = 8


class AXISStreamItem(uvm_sequence_item):
    """One AXI4-Stream beat of the axi4s_dma -> chip_top stream.

    Populated by AXISMonitorAgent's passive monitor as it observes
    m_axis_tdata/tvalid/tready/tlast/tkeep inside chip_top; not driven
    by any sequence (the stream itself is produced entirely by RTL --
    see axi4s_dma.v -- once a descriptor is programmed through
    csr_agent/axi_master_agent).

    Attributes:
        tdata: 64-bit beat payload.
        tkeep: 8-bit byte-valid mask (0xFF for every beat in this
            project, since every transfer is a whole number of 64-bit
            words -- see axi4s_dma.v).
        tlast: True on the final beat of a transfer.
        beat_count: 1-based index of this beat within its transfer,
            set by the monitor as it reconstructs the burst.
        transfer_id: monotonically increasing counter, incremented by
            the monitor each time a TLAST beat is observed.
    """

    def __init__(self, name, tdata=0, tkeep=0xFF, tlast=False,
                 beat_count=0, transfer_id=0):
        """Construct an AXISStreamItem.

        Args:
            name: pyuvm sequence item name.
            tdata: 64-bit beat payload.
            tkeep: 8-bit byte-valid mask.
            tlast: True if this is the final beat of a transfer.
            beat_count: 1-based beat index within the current transfer.
            transfer_id: identifier of the transfer this beat belongs to.
        """
        super().__init__(name)
        self.tdata = tdata
        self.tkeep = tkeep
        self.tlast = tlast
        self.beat_count = beat_count
        self.transfer_id = transfer_id

    def __str__(self):
        """Return a concise, human-readable summary for log messages."""
        return (
            f"AXISStreamItem(xfer={self.transfer_id} beat={self.beat_count} "
            f"tdata={self.tdata:#018x} tlast={self.tlast})"
        )
