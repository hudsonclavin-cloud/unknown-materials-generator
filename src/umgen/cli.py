"""Command-line interface.

    umgen index                 download the Materials Project indexes (needed once, and after a database release)
    umgen run --n 400 --seed 0  generate, relax, check and report
    umgen run --parents metal   ... drawing only metallic parents (or intermetallic), phonon checks by estimated Tc
    umgen check Li3YCl6 ...     run the novelty cascade on given formulas
    umgen report RUN_DIR        rebuild the report files of a finished run
    umgen recheck RUN_DIR       finish the metered literature search for a run's unknown candidates
                                (--failed: also redo candidates a failed source left inconclusive)
    umgen phonons RUN_DIR       dynamic-stability checks for a finished run (--top 8 --by tc)
    umgen web RUN_DIR ...       export runs for the explorer page in web/ (also a single-file standalone.html)
    umgen serve --open          the explorer page with a Run button: set up, start runs and watch them in the browser
    umgen eph data|train|apply|moments|lambda|qe
                                electron-phonon coupling: get Alexandria's DFPT couplings, train the surrogate,
                                estimate a run's candidates, read a2F or matdyn output, write a QE package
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
from .config import MAGNETIC_ELEMENTS, NOVELTY_SOURCES, PARENT_SET_ARMS, PARENT_SETS, RunConfig, default_cache_dir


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
    p_run.add_argument("--parents", choices=PARENT_SETS, default=defaults.parents,
                       help="which Materials Project parents the substitution arms draw from: all; metal "
                            "(parents MP calls metallic); intermetallic (those metals with no H, N, O, S, Se, "
                            "Te or halogen). The two metallic sets bring their own arm weights and pick "
                            "phonon targets by estimated Tc unless --arms or --phonons-by say otherwise")
    p_run.add_argument("--arms", type=_parse_arms, default=None,
                       help="generator weights, e.g. ionic=0.45,orbit=0.4,element=0.1,denovo=0.05 "
                            "(default depends on --parents)")
    p_run.add_argument("--rounds", type=int, default=defaults.rounds,
                       help="more than 1 feeds the best survivors back in as parents")
    p_run.add_argument("--temperature", type=float, default=defaults.temperature,
                       help="substitution sampling temperature; higher explores less likely swaps")
    p_run.add_argument("--max-sites", type=int, default=defaults.max_sites, help="atoms in the primitive cell (max 50)")
    p_run.add_argument("--max-elements", type=int, default=defaults.max_elements)
    p_run.add_argument("--allow-hydrogen", action="store_true",
                       help="also use hydrogen-bearing parents and substitutions (left out by default)")
    p_run.add_argument("--exclude", default="", metavar="EL,EL",
                       help="further elements to leave out, comma separated; 'magnetic' stands for "
                            + ",".join(sorted(MAGNETIC_ELEMENTS)))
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
    p_run.add_argument("--phonons-by", choices=("hull", "tc"), default=None,
                       help="best by distance to the hull, or by estimated Tc among expected metals "
                            "(default: tc with --parents metal or intermetallic, hull otherwise)")
    p_run.add_argument("--no-consistency", action="store_true", help="skip the second relaxation of the shortlist")
    p_run.add_argument("--resume", action="store_true", help="reuse relaxations from an interrupted run in --out")
    p_run.add_argument("--no-coupling", action="store_true",
                       help="skip the electron-phonon coupling estimate even when its model is trained")

    p_check = sub.add_parser("check", help="run the novelty cascade on formulas")
    p_check.add_argument("formulas", nargs="+")
    p_check.add_argument("--no-openalex", action="store_true", help="skip the metered literature search")
    p_check.add_argument("--json", action="store_true", help="print the full records as JSON")

    p_report = sub.add_parser("report", help="rebuild the report files of a finished run")
    p_report.add_argument("run_dir", type=Path)

    p_re = sub.add_parser("recheck", help="finish the literature search for unknown candidates of a finished run")
    p_re.add_argument("run_dir", type=Path)
    p_re.add_argument("--max", type=int, default=None, help="search at most this many (default: all)")
    p_re.add_argument("--failed", action="store_true",
                      help="also check again the candidates left inconclusive because a source failed "
                           "(e.g. a database that was down during the run)")

    p_web = sub.add_parser("web", help="export finished runs as data.json for the explorer page in web/")
    p_web.add_argument("run_dir", type=Path, nargs="+",
                       help="one or more finished runs; with several the page gets a run picker, first run shown first")
    p_web.add_argument("--out", type=Path, default=Path("web"), help="directory of the page (default: web)")

    p_ph = sub.add_parser("phonons", help="dynamic-stability checks for candidates of a finished run")
    p_ph.add_argument("run_dir", type=Path)
    p_ph.add_argument("--top", type=int, default=8, help="check at most this many (default 8)")
    p_ph.add_argument("--by", choices=("tc", "hull"), default="tc",
                      help="highest estimated Tc among expected metals first (default), or closest to the hull")
    p_ph.add_argument("--cid", action="append", default=None, metavar="ID",
                      help="check this candidate (id or formula) instead of choosing; may be given more than once")

    p_serve = sub.add_parser("serve", help="the explorer page with a Run button: start runs and watch them in the browser")
    p_serve.add_argument("--port", type=int, default=8765, help="port on this computer (default 8765; the next free "
                         "one is taken when it is busy)")
    p_serve.add_argument("--results", type=Path, default=Path("results"),
                         help="where runs are written and read (default: results)")
    p_serve.add_argument("--open", action="store_true", help="open the page in the web browser")
    p_serve.add_argument("--allow-host", action="append", default=[], metavar="HOST",
                         help="also answer requests addressed to this host name (e.g. a forwarded port); "
                              "the server still listens on this computer only")

    p_eph = sub.add_parser("eph", help="electron-phonon coupling: data, surrogate, estimates and DFPT hand-off")
    eph = p_eph.add_subparsers(dest="eph_command", required=True)
    e_data = eph.add_parser("data", help="download and reduce Alexandria's PBEsol phonon release (about 5 GB, streamed)")
    e_data.add_argument("--workers", type=int, default=3, help="files fetched at once (default 3)")
    e_train = eph.add_parser("train", help="train the coupling surrogate and the metal gate; prints held-out scores")
    e_train.add_argument("--workers", type=int, default=4)
    e_train.add_argument("--seed", type=int, default=0)
    e_apply = eph.add_parser("apply", help="estimate the coupling for a finished run and rewrite its files")
    e_apply.add_argument("run_dir", type=Path)
    e_mom = eph.add_parser("moments", help="lambda, omega_log, omega_2 and Tc from an EPW a2f file")
    e_mom.add_argument("a2f", type=Path)
    e_mom.add_argument("--column", type=int, default=1, help="phonon-smearing column (1 = the smallest)")
    e_mom.add_argument("--lowest-mev", type=float, default=1.0, help="leave out frequencies up to this (default 1)")
    e_mom.add_argument("--mass-amu", type=float, default=None, help="for eta = M <omega^2> lambda")
    e_lam = eph.add_parser("lambda", help="Tc from matdyn.x's lambda table (la2F)")
    e_lam.add_argument("lambda_file", type=Path)
    e_lam.add_argument("--broadening", type=float, default=0.030,
                       help="headline broadening in Ry (0.030: Alexandria's and the surrogate's; RT-SuperConductor's "
                            "chain report uses 0.020)")
    e_qe = eph.add_parser("qe", help="write a Quantum ESPRESSO electron-phonon package for a run's candidate")
    e_qe.add_argument("run_dir", type=Path)
    e_qe.add_argument("cid", help="candidate id, or a formula of the run")
    e_qe.add_argument("--out", type=Path, required=True,
                      help="where the package directory goes (RT-SuperConductor: data/benchmarks/candidates)")
    e_qe.add_argument("--relaxed", type=Path, default=None, help="a finished pw.x vc-relax output for this package")
    e_qe.add_argument("--pp-dir", type=Path, default=None,
                      help="pseudopotential folder, to record checksums (default: OUT/pp when it exists)")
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

    from . import progress as prog

    def progress(kind: str, done: int, total: int | None) -> None:
        prog.emit(f"index_{kind}", done, total)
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
        step = 400
        for start in range(0, len(ids), step):
            prog.emit("structures", start, len(ids))
            pool.prefetch(ids[start:start + step])
        prog.emit("structures", len(ids), len(ids))
        prog.emit("pairdist")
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
        coupling_estimates=not args.no_coupling, parents=args.parents,
        phonons_by=args.phonons_by or ("hull" if args.parents == "all" else "tc"),
        cache_dir=cache_dir, out_dir=args.out or Path("results") / f"seed-{args.seed}",
    )
    config.arms = dict(args.arms) if args.arms else dict(PARENT_SET_ARMS[args.parents])
    excluded = set(config.exclude_elements)
    if args.allow_hydrogen:
        excluded.discard("H")
    for item in (e.strip() for e in args.exclude.split(",") if e.strip()):
        excluded |= set(MAGNETIC_ELEMENTS) if item.lower() == "magnetic" else {item}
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

    from .web import STANDALONE_NAME

    try:
        path = export(args.run_dir, args.out)
    except FileNotFoundError as exc:
        print(f"not a finished run: {exc.filename} is missing", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"wrote {path} ({path.stat().st_size / 1e3:.0f} kB) for {len(args.run_dir)} run(s)")
    standalone = Path(args.out) / STANDALONE_NAME
    if standalone.is_file():
        print(f"wrote {standalone} ({standalone.stat().st_size / 1e3:.0f} kB): the page with the data inside, "
              "opens with a double-click")
    print(f"{Path(args.out) / 'index.html'} reads data.json: publish both files for a read-only copy, or run "
          "'umgen serve --open' for the page with the Run button")
    return 0


def _find_candidate(run_dir: Path, key: str):
    from .types import Candidate

    with (run_dir / "candidates.jsonl").open(encoding="utf-8") as fh:
        found = [Candidate.from_dict(json.loads(line)) for line in fh
                 if line.strip() and (f'"cid": "{key}"' in line or f'"formula": "{key}"' in line)]
    found = [c for c in found if c.cid == key or c.formula == key]
    found = [c for c in found if c.status != "rejected"] or found
    if not found:
        raise ValueError(f"no candidate {key!r} in {run_dir}")
    return sorted(found, key=lambda c: ((c.stability or {}).get("e_above_hull", 9.9), c.cid))[0]


def cmd_eph(args: argparse.Namespace, cache_dir: Path) -> int:
    from .eph import physics

    sub = args.eph_command
    if sub == "data":
        from .eph import alexandria

        meta = alexandria.download(cache_dir, workers=args.workers, progress=lambda m: print(m, file=sys.stderr))
        print(f"{meta['files_reduced']} of {meta['files_expected']} files reduced in {alexandria.data_dir(cache_dir)}")
        return 0 if meta["files_reduced"] == meta["files_expected"] else 1
    if sub == "train":
        from .eph import model

        say = lambda m: print(m, file=sys.stderr)  # noqa: E731
        gate = model.train_gate(cache_dir, args.workers, args.seed, say)
        report = model.train_surrogate(cache_dir, args.workers, args.seed, say)
        print(json.dumps({"surrogate_test": report["test"], "surrogate_validation": report["validation"],
                          "reference_network_same_split": report["reference_network_same_split"],
                          "test_scorings_so_far": report["test_scorings_so_far"], "gate_test": gate.get("test")},
                         indent=1))
        return 0
    if sub == "apply":
        from .pipeline import add_coupling_estimates

        result = add_coupling_estimates(args.run_dir, cache_dir, lambda m: print(m, file=sys.stderr))
        print(f"estimated {result.get('estimated', 0)}; expected metals {result.get('expected_metals', 0)}")
        return 0 if result.get("estimated") else 1
    if sub == "moments":
        m = physics.a2f_moments(*physics.read_epw_a2f(args.a2f, args.column), lowest_mev=args.lowest_mev,
                                mass_amu=args.mass_amu)
        m.update(physics.tc_table(m["lambda"], m["omega_log_k"], m["omega_2_k"]))
        print(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in m.items()}, indent=1))
        return 0
    if sub == "lambda":
        table = physics.read_qe_lambda_table(args.lambda_file.read_text(encoding="utf-8", errors="replace"))
        row = physics.headline_row(table, args.broadening)
        if row is None:
            print(f"{args.lambda_file}: no 'Broadening ... lambda ... omega_ln' rows", file=sys.stderr)
            return 2
        row.update(physics.tc_table(row["lambda"], row["omega_log_k"]))
        row["note"] = ("matdyn's table has no omega_2, so the Allen-Dynes value carries f1 only: a lower bound "
                       "of the full equation; use `umgen eph moments` on the a2F file for the full value")
        print(json.dumps({"headline": row, "all_broadenings": table}, indent=1))
        return 0
    if sub == "qe":
        from .eph import qe

        cand = _find_candidate(args.run_dir, args.cid)
        name = qe.package_name(cand.formula, cand.cid)
        ph = cand.phonons or {}
        failure = None
        if ph.get("ok") and ph.get("dynamically_stable") is False:
            failure = (f"umgen's machine-learned phonon check found imaginary modes (lowest "
                       f"{ph.get('min_frequency_thz')} THz) in the relaxed structure of {cand.formula} ({cand.cid}).")
        eph_est = cand.eph or {}
        if eph_est and not eph_est.get("applicable"):
            failure = ((failure + "\n") if failure else "") + (
                f"The metal gate gives p(metal) = {eph_est.get('p_metal')}: an insulator is expected, and an "
                "insulator has no electron-phonon superconductivity unless doped.")
        provenance = {"formula": cand.formula, "umgen_candidate": cand.cid, "umgen_run": str(args.run_dir),
                      "parent": cand.template_id, "e_above_hull_ev_per_atom": (cand.stability or {}).get("e_above_hull"),
                      "novelty_verdict": (cand.novelty or {}).get("verdict"), "coupling_estimate": eph_est or None,
                      "status": "proposed hypothetical compound, unverified"}
        pp_dir = args.pp_dir or ((args.out / "pp") if (args.out / "pp").is_dir() else None)   # chain.conf copies ../pp
        path = qe.write_package(args.out, name, cand.structure, provenance, relax_out=args.relaxed,
                                pp_dir=pp_dir, precheck_failure=failure)
        print(f"wrote {path}" + ("; PRECHECK_FAILED.txt written (see inside)" if failure else ""))
        return 0
    return 2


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
            result = complete_literature_search(args.run_dir, cache_dir, args.max, retry_failed=args.failed)
            retried = f" ({result['retried_failed']} inconclusive after a failed source)" if result["retried_failed"] else ""
            print(f"searched {result['searched']}{retried}; verdict changed for {len(result['changed'])}: "
                  + ", ".join(f"{f} -> {v}" for f, v in sorted(result["changed"].items())))
            return 0
        if args.command == "web":
            return cmd_web(args)
        if args.command == "phonons":
            from .pipeline import add_phonon_checks
            result = add_phonon_checks(args.run_dir, cache_dir, args.top, args.by, progress=print, cids=args.cid)
            print(f"checked {result['checked']}: " + ", ".join(
                f"{f} {'stable' if v else 'unstable' if v is False else 'failed'}" for f, v in result["results"].items()))
            return 0
        if args.command == "eph":
            return cmd_eph(args, cache_dir)
        if args.command == "serve":
            from .server import serve
            return serve(cache_dir, args.results, port=args.port, open_browser=args.open, extra_hosts=args.allow_host)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
