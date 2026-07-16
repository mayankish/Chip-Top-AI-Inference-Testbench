"""csr_item.py -- sequence item for register-name-based CSR access,
consumed by csr_agent's layered driver (see agents/csr_agent.py).

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
from pyuvm import uvm_sequence_item

VALID_OPS = ("read", "write")


class CSRItem(uvm_sequence_item):
    """A single named-register CSR operation.

    csr_agent.py's driver is a THIN LAYER over AXIMasterAgent: it does
    not wiggle chip_top's M0 pins itself. Instead it translates a
    CSRItem's reg_name into the matching address (tb/__init__.py's
    REG_* constants, kept in exact sync with rtl/csr_block.v), builds an
    AXIMasterItem, and sends it through AXIMasterAgent's sequencer --
    the classic UVM "layered sequence" pattern, and the reason this
    project has two separate AXI-facing agents instead of one.

    Attributes:
        reg_name: register name, one of csr_block.v's register names
            ("CTRL", "STATUS", "MATRIX_DIM", "INFER_COUNT",
            "ERROR_COUNT", "INTERRUPT_EN").
        reg_addr: resolved address for reg_name, filled in by the
            driver from tb/__init__.py's REG_* map.
        value: value to write (op == "write"); ignored for reads.
        op: "read" or "write".
        expected_value: for reads used as a checking helper (e.g. by
            poll_until), the value being waited for; unused for plain
            reads/writes.
        result: for reads, the value returned by the DUT, filled in by
            the driver after completion.
    """

    def __init__(self, name, reg_name="", value=0, op="read",
                 expected_value=None):
        """Construct a CSRItem.

        Args:
            name: pyuvm sequence item name.
            reg_name: target register name.
            value: value to write (only meaningful when op == "write").
            op: "read" or "write".
            expected_value: optional value being polled for; purely
                informational, used by csr_agent.poll_until() for log
                messages.

        Raises:
            ValueError: if op is not one of VALID_OPS.
        """
        super().__init__(name)
        if op not in VALID_OPS:
            raise ValueError(f"CSRItem op {op!r} not in {VALID_OPS}")
        self.reg_name = reg_name
        self.reg_addr = None
        self.value = value
        self.op = op
        self.expected_value = expected_value
        self.result = None

    def __str__(self):
        """Return a concise, human-readable summary for log messages."""
        if self.op == "write":
            return f"CSRItem(WR {self.reg_name}={self.value:#010x})"
        return f"CSRItem(RD {self.reg_name} -> {self.result})"
