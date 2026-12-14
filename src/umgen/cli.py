"""Command-line interface.

    umgen index                 download the Materials Project indexes (needed once, and after a database release)
    umgen run --n 400 --seed 0  generate, relax, check and report
    umgen check Li3YCl6 ...     run the novelty cascade on given formulas
    umgen report RUN_DIR        rebuild the report files of a finished run
    umgen recheck RUN_DIR       finish the metered literature search for a run's unknown candidates
    umgen web RUN_DIR           export a run for the explorer page in web/
"""
from __future__ import annotations

import argparse
import json
import logging
import shlex
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .config import NOVELTY_SOURCES, RunConfig, default_cache_dir


def _parse_arms(text: str) -> dict[str, float]:
    """Parse ``ionic=0.5,orbit=0.5`` into weights. Weights need not sum to one."""
    arms: dict[str, float] = {}
    for part in text.split(","):
        if not part.strip():
            continue
        name, _, value = part.partition("=")
        try:
            arms[name.strip()] = float(value) if value else 1.0
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"bad arm weight in {part!r}") from exc
    if not arms or all(w <= 0 for w in arms.values()):
        raise argparse.ArgumentTypeError("at least one arm needs a positive weight")
    return arms


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="umgen", description="Seeded random generator of hypothetical inorganic "
                                     "compounds that pass plausibility checks and are absent from known databases.")
    parser.add_argument("--version", action="version", version=f"umgen {__version__}")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="cache directory (default: $UMGEN_CACHE or ./.umgen_cache)")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="download or refresh the local Materials Project indexes")
    p_index.add_argument("--force", action="store_true", help="rebuild even when the local index is current")
    p_index.add_argument("--templates", type=int, default=3000, metavar="N",
                         help="also cache N parent structures and build the pair-distance statistics "
                              "from them (0 to skip, -1 for all; default 3000)")

    defaults = RunConfig()
    p_run = sub.add_parser("run", help="generate candidates and write a report")
    p_run.add_argument("--n", type=int, default=defaults.n_candidates, help="candidates to draw per round")
    p_run.add_argument("--seed", type=int, default=defaults.seed)
    p_run.add_argument("--out", type=Path, default=None, help="output directory (default results/seed-<seed>)")
    p_run.add_argument("--arms", type=_parse_arms, default=None,
                       help="generator weights, e.g. ionic=0.45,orbit=0.4,element=0.1,denovo=0.05")
    p_run.add_argument("--rounds", type=int, default=defaults.rounds,
                       help="more than 1 feeds the best survivors back in as parents")
    p_run.add_argument("--temperature", type=float, default=defaults.temperature,
                       help="substitution sampling temperature; higher explores less likely swaps")
    p_run.add_argument("--max-sites", type=int, default=defaults.max_sites, help="atoms in the primitive cell (max 50)")
    p_run.add_argument("--max-elements", type=int, default=defaults.max_elements)
    p_run.add_argument("--allow-hydrogen", action="store_true",
                       help="also use hydrogen-bearing parents and substitutions (left out by default)")
    p_run.add_argument("--exclude", default="", metavar="EL,EL",
                       help="further elements to leave out, comma separated")
    p_run.add_argument("--model", default=defaults.model, choices=["mattersim-1m", "sevenn-0", "chgnet"])
    p_run.add_argument("--workers", type=int, default=defaults.workers, help="relaxation processes")
    p_run.add_argument("--ehull", type=float, default=defaults.ehull_keep,
                       help="keep candidates predicted within this many eV/atom of the hull")
    p_run.add_argument("--controls", type=float, default=defaults.controls_fraction,
                       help="share of already-known candidates relaxed as known-answer controls")
    p_run.add_argument("--sources", default=",".join(NOVELTY_SOURCES),
                       help="novelty sources, comma separated (default: all)")
    p_run.add_argument("--openalex-max", type=int, default=defaults.openalex_max,
                       help="literature searches are metered; search at most this many candidates")
    p_run.add_argument("--phonons-top", type=int, default=defaults.phonons_top,
                       help="run the dynamic-stability check on this many of the best unknown candidates")
    p_run.add_argument("--no-consistency", action="store_true", help="skip the second relaxation of the shortlist")
    p_run.add_argument("--resume", action="store_true", help="reuse relaxations from an interrupted run in --out")

    p_check = sub.add_parser("check", help="run the novelty cascade on formulas")
    p_check.add_argument("formulas", nargs="+")
    p_check.add_argument("--no-openalex", action="store_true", help="skip the metered literature search")
    p_check.add_argument("--json", action="store_true", help="print the full records as JSON")

    p_report = sub.add_parser("report", help="rebuild the report files of a finished run")
    p_report.add_argument("run_dir", type=Path)

    p_re = sub.add_parser("recheck", help="finish the literature search for unknown candidates of a finished run")
    p_re.add_argument("run_dir", type=Path)
    p_re.add_argument("--max", type=int, default=None, help="search at most this many (default: all)")

    p_web = sub.add_parser("web", help="export a finished run as data.json for the explorer page in web/")
    p_web.add_argument("run_dir", type=Path)
    p_web.add_argument("--out", type=Path, default=Path("web"), help="directory of the page (default: web)")
    return parser


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    if not verbose:
        for noisy in ("urllib3", "pymatgen", "matplotlib", "torch"):
            logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_index(args: argparse.Namespace, cache_dir: Path) -> int:
    from .mp.client import MPClient
    from .mp.index import MPIndex

    def progress(kind: str, done: int, total: int | None) -> None:
        print(f"  {kind}: {done:,} of {total:,} rows" if total else f"  {kind}: {done:,} rows", file=sys.stderr)

    client = MPClient()
    index = MPIndex.build(client, cache_dir, force=args.force, progress=progress)
    print(f"Materials Project index {index.db_version}: {index.n_summary} materials, {index.n_thermo} GGA/GGA+U thermo rows")
    if args.templates != 0:
        from .generate.templates import TemplatePool
        from .pairdist import build_library_from_pool

        defaults = RunConfig()
        pool = TemplatePool(index, client, cache_dir, max_sites=defaults.max_sites,
                            max_ehull=defaults.template_max_ehull,
                            experimental_only=defaults.template_experimental_only,
                            exclude_elements=defaults.exclude_elements, max_elements=defaults.max_elements)
        ids = [r["material_id"] for r in pool.rows]
        if args.templates > 0:
            step = max(1, len(ids) // args.templates)   # an even, deterministic spread over the sorted ids
            ids = ids[::step][: args.templates]
        print(f"caching {len(ids)} of {len(pool.rows)} parent structures", file=sys.stderr)
        pool.prefetch(ids)
        library = build_library_from_pool(cache_dir, pool)
        print(f"pair-distance statistics built for {library.n_pairs} element pairs")
    return 0


def cmd_run(args: argparse.Namespace, cache_dir: Path, argv: Sequence[str]) -> int:
    from .pipeline import Pipeline

    if not 1 <= args.max_sites <= 50:
        print("--max-sites must be between 1 and 50", file=sys.stderr)
        return 2
    config = RunConfig(
        seed=args.seed, n_candidates=args.n, rounds=args.rounds, temperature=args.temperature,
        max_sites=args.max_sites, max_elements=args.max_elements, model=args.model, workers=args.workers,
        ehull_keep=args.ehull, controls_fraction=args.controls,
        novelty_sources=tuple(s.strip() for s in args.sources.split(",") if s.strip()),
        openalex_max=args.openalex_max, phonons_top=args.phonons_top, consistency_check=not args.no_consistency,
        cache_dir=cache_dir, out_dir=args.out or Path("results") / f"seed-{args.seed}",
    )
    if args.arms:
        config.arms = args.arms
    excluded = set(config.exclude_elements)
    if args.allow_hydrogen:
        excluded.discard("H")
    excluded |= {e.strip() for e in args.exclude.split(",") if e.strip()}
    config.exclude_elements = tuple(sorted(excluded))
    unknown_sources = set(config.novelty_sources) - set(NOVELTY_SOURCES)
    if unknown_sources:
        print(f"unknown novelty sources: {sorted(unknown_sources)}; choose from {list(NOVELTY_SOURCES)}", file=sys.stderr)
        return 2
    command = "umgen " + " ".join(shlex.quote(a) for a in argv)
    summary = Pipeline(config).run(resume=args.resume, command=command)
    written = summary["written"]
    print(f"{written['unknown']} unknown candidates written to {Path(config.out_dir) / 'unknown_candidates.csv'}")
    print(f"report: {Path(config.out_dir) / 'REPORT.md'}")
    return 0


def cmd_check(args: argparse.Namespace, cache_dir: Path) -> int:
    from pymatgen.core import Composition

    from .mp.index import MPIndex
    from .novelty.cascade import NoveltyChecker

    checker = NoveltyChecker(MPIndex.load(cache_dir), cache_dir)
    records = {}
    for text in args.formulas:
        try:
            formula = Composition(text).reduced_formula
        except Exception as exc:
            print(f"{text}: not a chemical formula ({exc})", file=sys.stderr)
            return 2
        pre = checker.prescreen(formula)
        record = checker.check(formula, use_openalex=not args.no_openalex)
        records[formula] = record
        if not args.json:
            hits = sorted(n for n, r in record["sources"].items() if r.get("status") == "hit")
            failed = sorted(n for n, r in record["sources"].items() if r.get("status") == "error")
            print(f"{formula}: {record['verdict']}"
                  + (f"; in Materials Project ({len(pre.get('mp_ids') or [])} entries)" if pre.get("in_mp") else "")
                  + (f"; found in {', '.join(hits)}" if hits else "")
                  + (f"; failed: {', '.join(failed)}" if failed else "")
                  + (f"; flags: {', '.join(record['flags'])}" if record.get("flags") else ""))
    if args.json:
        print(json.dumps(records, indent=2, sort_keys=True, default=str))
    else:
        print(checker.coverage_statement())
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from . import report
    from .types import Candidate

    run_dir = args.run_dir
    try:
        summary = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        with (run_dir / "candidates.jsonl").open(encoding="utf-8") as fh:
            candidates = [Candidate.from_dict(json.loads(line)) for line in fh if line.strip()]
    except FileNotFoundError as exc:
        print(f"{run_dir} is not a finished run: {exc.filename} is missing", file=sys.stderr)
        return 2
    written = report.write_outputs(run_dir, candidates, summary)
    print(f"rewrote report files in {run_dir}: {written}")
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    from .web import export

    try:
        path = export(args.run_dir, args.out)
    except FileNotFoundError as exc:
        print(f"{args.run_dir} is not a finished run: {exc.filename} is missing", file=sys.stderr)
        return 2
    print(f"wrote {path} ({path.stat().st_size / 1e3:.0f} kB); open {Path(args.out) / 'index.html'} "
          "through a local web server, e.g. python -m http.server")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    _configure_logging(args.verbose)
    cache_dir = (args.cache_dir or default_cache_dir()).expanduser().resolve()
    try:
        if args.command == "index":
            return cmd_index(args, cache_dir)
        if args.command == "run":
            return cmd_run(args, cache_dir, argv)
        if args.command == "check":
            return cmd_check(args, cache_dir)
        if args.command == "report":
            return cmd_report(args)
        if args.command == "recheck":
            from .pipeline import complete_literature_search
            result = complete_literature_search(args.run_dir, cache_dir, args.max)
            print(f"searched {result['searched']}; verdict changed for {len(result['changed'])}: "
                  + ", ".join(f"{f} -> {v}" for f, v in sorted(result["changed"].items())))
            return 0
        if args.command == "web":
            return cmd_web(args)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
