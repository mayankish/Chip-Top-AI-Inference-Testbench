#!/usr/bin/env python3
"""generate_report.py -- reads sim_build/coverage.xml (exported by
test_stress.py at the end of a full test-all/regression run) and
prints a formatted functional-coverage summary. Backs the Makefile's
`coverage` target.

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
import os
import sys
import xml.etree.ElementTree as ET

COVERAGE_XML_PATH = os.path.join("sim_build", "coverage.xml")
MIN_COVERAGE_PERCENT = 80.0


def load_coverage_tree(path):
    """Parse the exported coverage XML file.

    Args:
        path: path to the coverage.xml file written by
            cocotb_coverage.coverage.coverage_db.export_to_xml().

    Returns:
        The XML root Element.
    """
    if not os.path.exists(path):
        print(f"ERROR: {path} not found.")
        print(
            "Run `make sim` (with the default MODULE) or `make test-all` "
            "first -- coverage.xml is written by tb/tests/test_stress.py "
            "at the end of a full run, since it is the last test in the "
            "regression order and cocotb-coverage's coverage_db "
            "accumulates cumulatively across every test in one "
            "simulation invocation."
        )
        sys.exit(1)
    return ET.parse(path).getroot()


def print_node(element, depth=0):
    """Recursively print one coverage node and its children, indented
    by tree depth.

    Args:
        element: an XML Element with cover_percentage/size/coverage
            attributes (as produced by coverage_db.export_to_xml()).
        depth: current recursion depth, used for indentation.
    """
    name = element.attrib.get("abs_name", element.tag)
    pct = float(element.attrib.get("cover_percentage", 0.0))
    size = element.attrib.get("size", "?")
    coverage = element.attrib.get("coverage", "?")
    indent = "  " * depth
    print(f"{indent}{name:60s} {pct:6.2f}%  ({coverage}/{size})")
    for child in element:
        if child.tag.startswith("bin"):
            continue
        print_node(child, depth + 1)


def main():
    """Load, print, and gate on the exported coverage report."""
    root = load_coverage_tree(COVERAGE_XML_PATH)

    print("=" * 78)
    print("P2 CHIP-TOP INFERENCE TB -- FUNCTIONAL COVERAGE REPORT")
    print(f"(source: {COVERAGE_XML_PATH})")
    print("=" * 78)
    print_node(root)
    print("=" * 78)

    overall = float(root.attrib.get("cover_percentage", 0.0))
    status = "PASS" if overall >= MIN_COVERAGE_PERCENT else "FAIL"
    print(f"OVERALL COVERAGE: {overall:.2f}%  (minimum required: {MIN_COVERAGE_PERCENT:.1f}%)  [{status}]")
    print("=" * 78)

    if overall < MIN_COVERAGE_PERCENT:
        sys.exit(1)


if __name__ == "__main__":
    main()
