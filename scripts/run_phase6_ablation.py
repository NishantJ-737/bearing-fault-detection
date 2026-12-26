"""Reproducible runner for the Phase 6 physics-informed ablation & robustness suite."""

from __future__ import annotations

import argparse
import json

from bearing_fault_detection.ablation import run_phase6_ablation
from bearing_fault_detection.logging_utils import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 6 physics-informed ablations.")
    parser.add_argument(
        "--config",
        default="configs/phase6_ablation.yaml",
        help="Path to Phase 6 YAML config.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes across feature sets.",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    setup_logging(level=args.log_level)
    out = run_phase6_ablation(args.config, max_workers=max(1, args.workers))
    print(
        json.dumps(
            {
                "elapsed_sec": out["elapsed_sec"],
                "best_physics_set_on_protocol_b_dev": out["best_physics_set_on_protocol_b_dev"],
                "figures_count": len(out["figures"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
