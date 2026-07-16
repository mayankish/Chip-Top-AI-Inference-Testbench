"""functional_coverage.py -- the four required functional covergroups
for the P2 chip-top inference testbench, built on cocotb-coverage.

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
from cocotb_coverage.coverage import CoverCross, CoverPoint, coverage_db

MIN_COVERAGE_PERCENT = 80.0

BYTE_RANGE_BINS = ("zero", "low", "mid", "high")
DST_SEL_BINS = ("weights", "activations", "readback")
BURST_LEN_BINS = (1, 2, 4, 8, 16)
GAP_CYCLES_BINS = ("no_gap", "short", "medium", "long")
INFERENCE_COUNT_BINS = ("one", "few", "many", "stress")

_COVERGROUP_NAMES = (
    "top.matrix_pattern_cg.cp_weight_range",
    "top.matrix_pattern_cg.cp_activation_range",
    "top.matrix_pattern_cg.cross_weight_activation",
    "top.dma_transfer_cg.cp_burst_len",
    "top.dma_transfer_cg.cp_dst_sel",
    "top.back_to_back_cg.cp_gap_cycles",
    "top.inference_count_cg.cp_count",
)


def _classify_byte_range(value):
    """Classify an 8-bit UNSIGNED byte value into matrix_pattern_cg's
    range bins.

    NOTE: weights/activations are stored as signed INT8 in RTL, but
    the spec's bins (zero=[0,0], low=[1,63], mid=[64,191],
    high=[192,255]) span the full 0-255 UNSIGNED byte space -- so
    callers must pass `value & 0xFF` (the raw bit pattern), not the
    signed-interpreted value, e.g. a weight of -1 (0xFF) classifies as
    "high", not as some negative-range bin that does not exist in the
    spec.

    Args:
        value: an 8-bit value in [0, 255].

    Returns:
        One of BYTE_RANGE_BINS ("zero", "low", "mid", "high").
    """
    if value == 0:
        return "zero"
    if 1 <= value <= 63:
        return "low"
    if 64 <= value <= 191:
        return "mid"
    return "high"


def _classify_gap_cycles(gap):
    """Classify an inter-inference idle-cycle gap into back_to_back_cg's
    bins.

    Args:
        gap: number of idle clock cycles between the end of one
            inference and the start of the next (0 for the
            zero-idle-cycle case test_back_to_back.py exercises).

    Returns:
        One of GAP_CYCLES_BINS.
    """
    if gap == 0:
        return "no_gap"
    if 1 <= gap <= 5:
        return "short"
    if 6 <= gap <= 20:
        return "medium"
    return "long"


def _classify_inference_count(count):
    """Classify a running inference count into inference_count_cg's
    bins.

    Args:
        count: total number of inferences completed so far in the
            current test.

    Returns:
        One of INFERENCE_COUNT_BINS.
    """
    if count == 1:
        return "one"
    if 2 <= count <= 10:
        return "few"
    if 11 <= count <= 100:
        return "many"
    return "stress"


@CoverPoint(
    "top.matrix_pattern_cg.cp_weight_range",
    xf=lambda weight_byte, activation_byte: _classify_byte_range(weight_byte),
    bins=list(BYTE_RANGE_BINS),
)
@CoverPoint(
    "top.matrix_pattern_cg.cp_activation_range",
    xf=lambda weight_byte, activation_byte: _classify_byte_range(activation_byte),
    bins=list(BYTE_RANGE_BINS),
)
@CoverCross(
    "top.matrix_pattern_cg.cross_weight_activation",
    items=[
        "top.matrix_pattern_cg.cp_weight_range",
        "top.matrix_pattern_cg.cp_activation_range",
    ],
)
def sample_matrix_pattern(weight_byte, activation_byte):
    """Sample one (weight, activation) element pair into
    matrix_pattern_cg. Call once per element (64 times per matrix pair
    used) with each value's raw unsigned byte pattern (value & 0xFF).

    Args:
        weight_byte: weight element, unsigned byte in [0, 255].
        activation_byte: activation element, unsigned byte in [0, 255].
    """


@CoverPoint(
    "top.dma_transfer_cg.cp_burst_len",
    xf=lambda burst_len, dst_sel: burst_len,
    bins=list(BURST_LEN_BINS),
)
@CoverPoint(
    "top.dma_transfer_cg.cp_dst_sel",
    xf=lambda burst_len, dst_sel: DST_SEL_BINS[dst_sel],
    bins=list(DST_SEL_BINS),
)
def sample_dma_transfer(burst_len, dst_sel):
    """Sample one DMA transfer's descriptor fields into dma_transfer_cg.

    Args:
        burst_len: number of beats in the transfer (1, 2, 4, 8, or 16).
        dst_sel: descriptor DSTSEL field (0=weights, 1=activations,
            2=readback).
    """


@CoverPoint(
    "top.back_to_back_cg.cp_gap_cycles",
    xf=lambda gap_cycles: _classify_gap_cycles(gap_cycles),
    bins=list(GAP_CYCLES_BINS),
)
def sample_gap(gap_cycles):
    """Sample the idle-cycle gap before an inference into
    back_to_back_cg.

    Args:
        gap_cycles: idle clock cycles since the previous inference
            completed (0 if launched with zero idle cycles).
    """


@CoverPoint(
    "top.inference_count_cg.cp_count",
    xf=lambda count: _classify_inference_count(count),
    bins=list(INFERENCE_COUNT_BINS),
)
def sample_inference_count(count):
    """Sample the running inference count into inference_count_cg.

    Args:
        count: total number of inferences completed so far in the
            current test (1-based).
    """


def report():
    """Print a per-covergroup coverage summary and return the overall
    percentage across all tracked coverage points/crosses.

    Returns:
        Overall coverage percentage (0.0-100.0) across every point
        registered under _COVERGROUP_NAMES.
    """
    print("=" * 72)
    print("FUNCTIONAL COVERAGE REPORT")
    print("=" * 72)

    total_size = 0
    total_covered = 0
    for name in _COVERGROUP_NAMES:
        item = coverage_db[name]
        size = item.size
        covered = item.cover_percentage * size / 100.0 if size else 0.0
        total_size += size
        total_covered += covered
        print(f"{name:55s} {item.cover_percentage:6.2f}%  ({int(round(covered))}/{size} bins)")

    overall = (total_covered / total_size * 100.0) if total_size else 0.0
    print("-" * 72)
    print(f"{'OVERALL':55s} {overall:6.2f}%")
    print("=" * 72)
    return overall
