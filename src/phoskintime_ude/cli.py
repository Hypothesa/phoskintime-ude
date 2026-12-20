"""Command line: ``phoskintime-ude {export,check,fit}``."""

from __future__ import annotations

import argparse
import json
import sys


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="phoskintime-ude", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    export = commands.add_parser("export", help="write the PEtab problem of a PhosKinTime run")
    export.add_argument("run_dir")
    export.add_argument("--out", required=True)
    export.add_argument("--project-dir", help="folder with the run's config.toml")

    check = commands.add_parser("check", help="compare the JAX model with PhosKinTime")
    check.add_argument("petab")
    check.add_argument("--tolerance", type=float, default=1e-4)

    fit = commands.add_parser("fit", help="train the correction; parameters stay frozen")
    fit.add_argument("petab")
    fit.add_argument("--out", required=True)
    fit.add_argument("--reactions", nargs="+", default=["*"], help="glob patterns")
    fit.add_argument("--steps", type=int, default=500)
    fit.add_argument("--learning-rate", type=float, default=1e-2)
    fit.add_argument("--penalty", type=float, default=0.1)
    fit.add_argument("--bound", type=float, default=3.0)
    fit.add_argument("--width", type=int, default=32)
    fit.add_argument("--depth", type=int, default=2)
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--holdout-times", nargs="*", type=float, default=[])
    fit.add_argument("--solver", default="kvaerno3")
    fit.add_argument("--skip-parity", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    from phoskintime_ude import UDE, export_run  # imports JAX

    if args.command == "export":
        print(export_run(args.run_dir, args.out, project_dir=args.project_dir))
        return 0
    if args.command == "check":
        parity = UDE.from_petab(args.petab).check(args.tolerance)
        print(
            f"compared {parity.n_compared} predictions, max relative difference "
            f"{parity.max_relative_difference:.3g}, tolerance {parity.tolerance:g}: "
            f"{'OK' if parity.ok else 'FAILED'}"
        )
        return 0 if parity.ok else 1
    ude = UDE.from_petab(args.petab, solver=args.solver)
    result = ude.fit(
        args.reactions,
        steps=args.steps,
        learning_rate=args.learning_rate,
        penalty=args.penalty,
        bound=args.bound,
        width=args.width,
        depth=args.depth,
        seed=args.seed,
        holdout_times=args.holdout_times,
        require_parity=not args.skip_parity,
        progress=lambda row: print(f"step {row['step']:5d}  loss {row['loss']:.6g}", flush=True),
    )
    result.save(args.out)
    print(json.dumps(result.summary, indent=2))
    print(result.reactions.head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
