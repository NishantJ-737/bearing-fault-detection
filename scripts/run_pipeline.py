"""Convenience entry point to execute the full Bearing Fault Detection pipeline."""

from __future__ import annotations

import sys

from bearing_fault_detection.cli import main

if __name__ == "__main__":
    sys.exit(main(["run-all", *sys.argv[1:]]))
