"""The explorer page with a Run button: ``umgen serve``.

A small web server for one person on one computer. It serves ``web/index.html`` with the finished runs of
the results folder, and it runs umgen's own commands (download the Materials Project data, a run, a
literature recheck, phonon checks, the superconductivity model, a DFPT input package) when the page asks,
one at a time, reporting their progress back to the page.

How it is kept safe:

* It listens on 127.0.0.1 only, so other computers cannot reach it.
* It answers only requests addressed to itself by name (``localhost`` or ``127.0.0.1`` with its port, the
  hosts given with ``--allow-host``, and inside a GitHub Codespace the codespace's own forwarded address).
  A web page that points its own domain name at 127.0.0.1 (DNS rebinding) is refused.
* Every ``/api/`` request needs the header ``X-Umgen-Token`` with a random value written into the page this
  server serves. Other web sites can neither read that page nor send that header (the server allows no
  cross-origin requests), so they cannot start jobs or read anything but the public page.
* Jobs are a fixed list of umgen commands whose parameters are checked one by one; nothing from a request
  reaches a shell.
* An API key typed into the page is stored in ``<cache>/settings.json`` with owner-only permissions and given
  to jobs in their environment. It is never sent back to the page and is masked in the job logs.
"""
from __future__ import annotations

import collections
import http.server
import io
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import webbrowser
import zipfile
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

from . import __version__
from .config import MAGNETIC_ELEMENTS, NOVELTY_SOURCES, PARENT_SETS, RunConfig
from .procs import popen_group_kwargs, stop_tree
from .progress import parse as parse_progress

log = logging.getLogger(__name__)

TOKEN_HEADER = "X-Umgen-Token"
MAX_BODY = 64 * 1024
LOG_LINES = 3000
MAX_ZIP_BYTES = 400 * 1024 * 1024
JOB_FILE = "job.json"
SETTINGS_FILE = "settings.json"
MP_KEY_RE = re.compile(r"^[A-Za-z0-9]{16,64}$")
RUN_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
CID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9()._-]{0,80}$")
ELEMENT_RE = re.compile(r"^[A-Z][a-z]?$")
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
MP_TEST_URL = "https://api.materialsproject.org/materials/summary/"
JOB_KINDS = ("index", "eph_setup", "run", "resume", "recheck", "phonons", "eph_apply", "qe")


def find_page(root: Path) -> Path:
    """``web/index.html``: next to the results folder's project, or in the source tree umgen runs from."""
    for base in (Path(root), Path(__file__).resolve().parents[2]):
        page = base / "web" / "index.html"
        if page.is_file():
            return page
    raise FileNotFoundError("web/index.html was not found: run umgen serve from the umgen folder")


# ------------------------------------------------------------------------------------------- settings
class Settings:
    """API keys typed into the page, kept in ``<cache>/settings.json`` readable by the owner only."""

    FIELDS = {"mp_api_key": "MP_API_KEY"}

    def __init__(self, cache_dir: Path) -> None:
        self.path = Path(cache_dir) / SETTINGS_FILE
        self._lock = threading.Lock()

    def load(self) -> dict[str, str]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {k: str(v) for k, v in data.items() if k in self.FIELDS and isinstance(v, str) and v}

    def save(self, changes: dict[str, str | None]) -> None:
        with self._lock:
            data = self.load()
            for key, value in changes.items():
                if value:
                    data[key] = value
                else:
                    data.pop(key, None)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            os.replace(tmp, self.path)
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass

    def env(self) -> dict[str, str]:
        saved = self.load()
        return {var: saved[key] for key, var in self.FIELDS.items() if saved.get(key)}

    def secrets(self) -> list[str]:
        values = list(self.load().values()) + [os.environ.get(v, "") for v in self.FIELDS.values()]
        return [v for v in values if len(v) >= 8]

    def status(self) -> dict[str, str]:
        saved = self.load()
        return {key: "saved" if saved.get(key) else "environment" if os.environ.get(var) else "none"
                for key, var in self.FIELDS.items()}


# ------------------------------------------------------------------------------------------------ jobs
class Job:
    """One umgen command (or a short chain of them) running as a child process."""

    def __init__(self, kind: str, label: str, steps: list[list[str]], run_key: str | None = None,
                 params: dict[str, Any] | None = None) -> None:
        self.id = secrets.token_hex(4)
        self.kind = kind
        self.label = label
        self.steps = steps
        self.run_key = run_key
        self.params = params or {}
        self.state = "starting"
        self.started = time.time()
        self.ended: float | None = None
        self.returncode: int | None = None
        self.error: str | None = None
        self.lines: collections.deque[tuple[int, str]] = collections.deque(maxlen=LOG_LINES)
        self.seq = 0
        self.stage: str | None = None
        self.stages: dict[str, dict[str, Any]] = {}
        self.cancel_requested = False
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()

    def add_line(self, text: str) -> None:
        with self.lock:
            self.seq += 1
            self.lines.append((self.seq, text))
            if re.search(r"\b(error|Traceback|failed)\b", text) and not text.startswith(" "):
                self.error = text[:500]

    def progress(self, record: dict[str, Any]) -> None:
        now = time.time()
        with self.lock:
            name = record["stage"]
            info = self.stages.get(name)
            if info is None:
                info = self.stages[name] = {"first": now, "order": len(self.stages)}
            self.stage = name
            done, total = record.get("done"), record.get("total")
            if done is not None:
                if done == 0 or "t0" not in info:
                    info["t0"], info["d0"] = now, done
                info["done"] = done
            if total is not None:
                info["total"] = total
            if record.get("note") or done is not None:   # a count without a note ends the earlier note
                info["note"] = record.get("note")
            info["updated"] = now

    def snapshot(self, since: int | None = None) -> dict[str, Any]:
        now = time.time()
        with self.lock:
            stages = []
            for name, info in sorted(self.stages.items(), key=lambda kv: kv[1]["order"]):
                entry = {"stage": name, "done": info.get("done"), "total": info.get("total"),
                         "note": info.get("note"), "seconds": round((info.get("updated", now) - info["first"]), 1)}
                done, total, d0 = info.get("done"), info.get("total"), info.get("d0", 0)
                if done is not None and total and done > d0 and done < total and "t0" in info:
                    rate = (info.get("updated", now) - info["t0"]) / (done - d0)
                    left = rate * (total - done) - (now - info.get("updated", now))
                    entry["eta_s"] = round(max(left, 0.0), 0)
                stages.append(entry)
            out = {"id": self.id, "kind": self.kind, "label": self.label, "state": self.state,
                   "run": self.run_key, "params": self.params, "started": self.started, "ended": self.ended,
                   "elapsed_s": round((self.ended or now) - self.started, 1), "returncode": self.returncode,
                   "error": self.error if self.state == "failed" else None, "stage": self.stage, "stages": stages,
                   "seq": self.seq}
            if since is not None:
                out["lines"] = [[n, t] for n, t in self.lines if n > since]
            return out


def _masker(secret_values: list[str]) -> Callable[[str], str]:
    def mask(text: str) -> str:
        for value in secret_values:
            if value in text:
                text = text.replace(value, "****")
        return text
    return mask


# ---------------------------------------------------------------------------------------------- state
class App:
    """Everything the request handler needs: folders, settings, the current job and the runs."""

    def __init__(self, cache_dir: Path, results_dir: Path, root: Path | None = None,
                 python: list[str] | None = None) -> None:
        self.root = Path(root or Path.cwd()).resolve()
        self.cache_dir = Path(cache_dir).resolve()
        self.results_dir = (self.root / results_dir).resolve() if not Path(results_dir).is_absolute() else Path(results_dir)
        self.python = python or [sys.executable, "-m", "umgen"]
        self.page = find_page(self.root)
        self.token = secrets.token_urlsafe(24)
        self.settings = Settings(self.cache_dir)
        self.job: Job | None = None
        self.lock = threading.Lock()
        self._runs_cache: dict[str, tuple[tuple, dict[str, Any]]] = {}
        self._bundle_cache: tuple[tuple, bytes] | None = None
        self.log_dir = self.cache_dir / "server" / "logs"

    # ---------------------------------------------------------------------------- runs on disk
    def run_dir(self, key: Any) -> Path:
        if not isinstance(key, str) or not RUN_KEY_RE.match(key):
            raise ValueError("not a run name")
        path = (self.results_dir / key).resolve()
        if path.parent != self.results_dir.resolve() or not path.is_dir():
            raise ValueError(f"no run {key!r} in {self.results_dir}")
        return path

    def list_runs(self) -> list[dict[str, Any]]:
        out = []
        if not self.results_dir.is_dir():
            return out
        running = self.job.run_key if self.job and self.job.state in ("starting", "running") else None
        for d in sorted(p for p in self.results_dir.iterdir() if p.is_dir() and RUN_KEY_RE.match(p.name)):
            complete = (d / "run.json").is_file() and (d / "candidates.jsonl").is_file()
            job = _read_json(d / JOB_FILE) or {}
            entry: dict[str, Any] = {"key": d.name, "complete": complete, "running": d.name == running,
                                     "resumable": bool(job.get("params")) and (d / "checkpoint.jsonl").is_file()}
            if complete:
                summary = _read_json(d / "run.json") or {}
                from .web import run_label
                entry.update(label=run_label(summary), finished=summary.get("finished_utc"),
                             coupling=bool((summary.get("coupling") or {}).get("estimated")))
            elif job or (d / "checkpoint.jsonl").is_file():
                params = job.get("params") or {}
                entry.update(label=job.get("label") or d.name, interrupted=d.name != running,
                             started=job.get("started_utc"), params=params)
            else:
                continue
            entry["mtime"] = max((p.stat().st_mtime for p in d.iterdir() if p.is_file()), default=0)
            out.append(entry)
        out.sort(key=lambda r: (-(r.get("mtime") or 0), r["key"]))
        return out

    def bundle_bytes(self) -> bytes:
        """``data.json`` for the page: every finished run, newest first."""
        from .web import build_data, load_run, run_label

        runs = [r for r in self.list_runs() if r["complete"]]
        stamp = tuple((r["key"], _mtime(self.results_dir / r["key"] / "run.json"),
                       _mtime(self.results_dir / r["key"] / "candidates.jsonl")) for r in runs)
        if self._bundle_cache and self._bundle_cache[0] == stamp:
            return self._bundle_cache[1]
        entries = []
        for key, *mt in stamp:
            cached = self._runs_cache.get(key)
            if cached and cached[0] == tuple(mt):
                entries.append(cached[1])
                continue
            try:
                summary, candidates = load_run(self.results_dir / key)
                entry = {"key": key, "label": run_label(summary), "data": build_data(summary, candidates)}
            except Exception as exc:  # noqa: BLE001 - one damaged run must not hide the others
                log.warning("run %s could not be read: %s", key, exc)
                continue
            self._runs_cache[key] = (tuple(mt), entry)
            entries.append(entry)
        body = json.dumps({"bundle": 1, "runs": entries}, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self._bundle_cache = (stamp, body)
        return body

    # ---------------------------------------------------------------------------- set-up checklist
    def setup_state(self) -> dict[str, Any]:
        import importlib.util

        mp_dir = self.cache_dir / "mp"
        meta = {}
        for name in ("mp_summary_index.jsonl.gz", "mp_thermo_GGA_GGA+U.jsonl.gz"):
            m = _read_json(mp_dir / (name + ".meta.json"))
            if m and (mp_dir / name).is_file() and m.get("complete", True) is not False:
                meta[name] = m
        index_ok = len(meta) == 2
        db_version = next((m.get("db_version") for m in meta.values()), None)
        structures = sum(1 for _ in (self.cache_dir / "structures").glob("*/*.json")) \
            if (self.cache_dir / "structures").is_dir() else 0
        eph_dir = self.cache_dir / "eph"
        eph_parts = len(list((eph_dir / "alexandria-ph-2025").glob("part-*.jsonl.gz")))
        from .eph.alexandria import N_FILES
        model_dir = eph_dir / "model"
        packages = {name: importlib.util.find_spec(mod) is not None for name, mod in
                    (("mattersim", "mattersim"), ("phonopy", "phonopy"), ("scikit-learn", "sklearn"),
                     ("pyxtal", "pyxtal"), ("smact", "smact"), ("torch", "torch"))}
        return {
            "mp_index": {"ok": index_ok, "db_version": db_version,
                         "materials": (meta.get("mp_summary_index.jsonl.gz") or {}).get("rows_written")},
            "structures": structures,
            "pairdist": (self.cache_dir / "pairdist" / "library.json").is_file(),
            "potential": {"installed": packages["mattersim"] and packages["torch"],
                          "weights": any((self.cache_dir / "models").glob("*.pth"))},
            "eph": {"files": eph_parts, "expected": N_FILES,
                    "trained": (model_dir / "surrogate.pkl").is_file() and (model_dir / "gate.pkl").is_file()},
            "packages": packages,
        }

    def state(self) -> dict[str, Any]:
        cpus = os.cpu_count() or 1
        defaults = RunConfig()
        return {
            "version": __version__, "python": sys.version.split()[0], "platform": sys.platform, "cpus": cpus,
            "root": str(self.root), "results": str(self.results_dir), "cache": str(self.cache_dir),
            "codespace": bool(os.environ.get("CODESPACES")),
            "setup": self.setup_state(), "keys": self.settings.status(), "runs": self.list_runs(),
            "job": self.job.snapshot() if self.job else None,
            "defaults": {"n": defaults.n_candidates, "workers": max(1, min(defaults.workers or 4, cpus)),
                         "ehull": defaults.ehull_keep, "openalex_max": defaults.openalex_max,
                         "phonons_top": 8, "max_sites": defaults.max_sites, "rounds": defaults.rounds,
                         "sources": list(defaults.novelty_sources), "all_sources": list(NOVELTY_SOURCES),
                         "parent_sets": list(PARENT_SETS)},
        }

    # ---------------------------------------------------------------------------- building jobs
    def build_job(self, body: dict[str, Any]) -> Job:
        kind = body.get("kind")
        if kind not in JOB_KINDS:
            raise ValueError(f"unknown job kind {kind!r}")
        if kind == "index":
            return Job("index", "Download the Materials Project data",
                       [["index"] + (["--force"] if body.get("force") is True else [])])
        if kind == "eph_setup":
            workers = _int(body.get("workers", self._workers()), "workers", 1, os.cpu_count() or 1)
            eph = self.setup_state()["eph"]
            steps = [] if eph["files"] >= eph["expected"] else [["eph", "data", "--workers", "3"]]
            steps.append(["eph", "train", "--workers", str(workers)])
            return Job("eph_setup", "Set up the superconductivity estimate", steps)
        if kind == "run":
            params = self.run_params(body)
            out = self.new_run_dir(params)
            label = _run_label(params)
            return Job("run", label, [self.run_args(params, out)], run_key=out.name, params=params)
        if kind == "resume":
            d = self.run_dir(body.get("run"))
            job = _read_json(d / JOB_FILE) or {}
            if not job.get("params"):
                raise ValueError("this run was not started from the page, so it cannot be resumed here")
            params = self.run_params(job["params"])
            return Job("run", (job.get("label") or d.name) + " (resumed)", [self.run_args(params, d) + ["--resume"]],
                       run_key=d.name, params=params)
        run_dir = self.run_dir(body.get("run"))
        rel = _rel(run_dir, self.root)
        if kind == "recheck":
            args = ["recheck", rel] + (["--failed"] if body.get("failed") is True else [])
            label = "Retry the sources that failed" if body.get("failed") is True else "Finish the literature search"
            return Job("recheck", label, [args], run_key=run_dir.name)
        if kind == "phonons":
            args = ["phonons", rel]
            cids = body.get("cids") or []
            if cids:
                if not isinstance(cids, list) or len(cids) > 20:
                    raise ValueError("cids must be a list of at most 20 candidate ids")
                for cid in cids:
                    args += ["--cid", _cid(cid)]
                label = "Phonon check: " + ", ".join(str(c) for c in cids[:3])
            else:
                top = _int(body.get("top", 8), "top", 1, 50)
                by = body.get("by", "tc")
                if by not in ("tc", "hull"):
                    raise ValueError("by must be tc or hull")
                args += ["--top", str(top), "--by", by]
                label = f"Phonon checks for the top {top}"
            return Job("phonons", label, [args], run_key=run_dir.name)
        if kind == "eph_apply":
            return Job("eph_apply", "Add superconductivity estimates", [["eph", "apply", rel]], run_key=run_dir.name)
        if kind == "qe":
            cid = _cid(body.get("cid"))
            return Job("qe", f"Write the DFPT input for {cid}",
                       [["eph", "qe", rel, cid, "--out", os.path.join(rel, "qe")]], run_key=run_dir.name,
                       params={"cid": cid})
        raise ValueError(f"unknown job kind {kind!r}")

    def _workers(self) -> int:
        return max(1, min(RunConfig().workers or 4, os.cpu_count() or 1))

    def run_params(self, body: dict[str, Any]) -> dict[str, Any]:
        cpus = os.cpu_count() or 1
        defaults = RunConfig()
        p: dict[str, Any] = {}
        p["n"] = _int(body.get("n", defaults.n_candidates), "draws", 1, 5000)
        seed = body.get("seed")
        p["seed"] = secrets.randbelow(1_000_000) if seed in (None, "") else _int(seed, "seed", 0, 2**31 - 1)
        parents = body.get("parents", "all")
        if parents not in PARENT_SETS:
            raise ValueError(f"parents must be one of {', '.join(PARENT_SETS)}")
        p["parents"] = parents
        p["no_magnetic"] = body.get("no_magnetic") is True
        extra = body.get("exclude") or []
        if not isinstance(extra, list) or len(extra) > 40:
            raise ValueError("exclude must be a list of element symbols")
        from pymatgen.core.periodic_table import Element
        for el in extra:
            if not isinstance(el, str) or not ELEMENT_RE.match(el) or not Element.is_valid_symbol(el):
                raise ValueError(f"not an element symbol: {el!r}")
        p["exclude"] = sorted(set(extra))
        p["phonons_top"] = _int(body.get("phonons_top", 8), "phonon checks", 0, 50)
        by = body.get("phonons_by", "auto")
        if by not in ("auto", "tc", "hull"):
            raise ValueError("phonons_by must be auto, tc or hull")
        p["phonons_by"] = by
        sources = body.get("sources") or list(defaults.novelty_sources)
        if not isinstance(sources, list) or not sources or any(s not in NOVELTY_SOURCES for s in sources):
            raise ValueError(f"sources must be some of {', '.join(NOVELTY_SOURCES)}")
        p["sources"] = [s for s in NOVELTY_SOURCES if s in sources]
        p["openalex_max"] = _int(body.get("openalex_max", defaults.openalex_max), "literature searches", 0, 1000)
        p["ehull"] = _float(body.get("ehull", defaults.ehull_keep), "hull limit", 0.0, 0.5)
        p["workers"] = _int(body.get("workers", self._workers()), "workers", 1, cpus)
        p["rounds"] = _int(body.get("rounds", defaults.rounds), "rounds", 1, 5)
        p["max_sites"] = _int(body.get("max_sites", defaults.max_sites), "atoms per cell", 2, 50)
        p["no_coupling"] = body.get("no_coupling") is True
        return p

    def new_run_dir(self, params: dict[str, Any]) -> Path:
        base = f"seed-{params['seed']}" + ("" if params["parents"] == "all" else f"-{params['parents']}")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        for k in range(1, 1000):
            name = base if k == 1 else f"{base}-{k}"
            path = self.results_dir / name
            if not path.exists():
                return path
        raise ValueError("too many runs with this seed")

    def run_args(self, p: dict[str, Any], out: Path) -> list[str]:
        args = ["run", "--n", str(p["n"]), "--seed", str(p["seed"]), "--parents", p["parents"],
                "--out", _rel(out, self.root), "--workers", str(p["workers"]),
                "--phonons-top", str(p["phonons_top"]), "--sources", ",".join(p["sources"]),
                "--openalex-max", str(p["openalex_max"]), "--ehull", f"{p['ehull']:g}"]
        if p["phonons_by"] != "auto":
            args += ["--phonons-by", p["phonons_by"]]
        exclude = (["magnetic"] if p["no_magnetic"] else []) + list(p["exclude"])
        if exclude:
            args += ["--exclude", ",".join(exclude)]
        if p["rounds"] != 1:
            args += ["--rounds", str(p["rounds"])]
        if p["max_sites"] != RunConfig().max_sites:
            args += ["--max-sites", str(p["max_sites"])]
        if p["no_coupling"]:
            args.append("--no-coupling")
        return args

    # ---------------------------------------------------------------------------- running jobs
    def start(self, job: Job) -> Job:
        with self.lock:
            if self.job and self.job.state in ("starting", "running"):
                raise RuntimeError("another job is running; wait for it or stop it first")
            self.job = job
        if job.kind == "run" and job.run_key:
            d = self.results_dir / job.run_key
            d.mkdir(parents=True, exist_ok=True)
            record = _read_json(d / JOB_FILE) or {}
            record.update(label=job.label.removesuffix(" (resumed)"), params=job.params,
                          started_utc=record.get("started_utc") or _utc(), umgen_version=__version__)
            (d / JOB_FILE).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        threading.Thread(target=self._run, args=(job,), name=f"umgen-job-{job.id}", daemon=True).start()
        return job

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(self.settings.env())
        env.update(PYTHONUNBUFFERED="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8", UMGEN_PROGRESS="1")
        env.setdefault("UMGEN_CACHE", str(self.cache_dir))
        return env

    def _run(self, job: Job) -> None:
        mask = _masker(self.settings.secrets())
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{job.kind}-{job.id}.log"
        job.state = "running"
        rc = 0
        try:
            with log_path.open("w", encoding="utf-8") as log_fh:
                for step in job.steps:
                    if job.cancel_requested:
                        break
                    cmd = [*self.python, "--cache-dir", str(self.cache_dir), *step]
                    shown = "umgen " + " ".join(step)
                    job.add_line("$ " + shown)
                    log_fh.write("$ " + shown + "\n")
                    proc = subprocess.Popen(cmd, cwd=self.root, env=self._env(), stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                            **popen_group_kwargs())
                    job.proc = proc
                    _pump(proc, job, log_fh, mask)
                    rc = proc.wait()
                    if rc != 0:
                        break
        except Exception as exc:  # noqa: BLE001 - reported to the page
            job.add_line(f"error: could not start the job: {type(exc).__name__}: {exc}")
            rc = -1
        job.returncode = rc
        job.ended = time.time()
        job.state = "cancelled" if job.cancel_requested else "done" if rc == 0 else "failed"
        if job.state == "failed" and not job.error:
            job.error = next((t for _, t in reversed(job.lines) if t.strip()), f"exit code {rc}")
        self._bundle_cache = None

    def cancel(self) -> Job | None:
        job = self.job
        if not job or job.state not in ("starting", "running"):
            return job
        job.cancel_requested = True
        job.add_line("stopping: the run keeps what it has saved and can be resumed")
        if job.proc is not None:
            threading.Thread(target=stop_tree, args=(job.proc,), daemon=True).start()
        return job

    def shutdown(self) -> None:
        job = self.job
        if job and job.proc is not None and job.state in ("starting", "running"):
            job.cancel_requested = True
            stop_tree(job.proc, grace=10.0)

    # ---------------------------------------------------------------------------- key check
    def test_mp_key(self) -> dict[str, Any]:
        import requests

        from .mp.client import DUMMY_KEY, USER_AGENT

        key = self.settings.env().get("MP_API_KEY") or os.environ.get("MP_API_KEY") or DUMMY_KEY
        try:
            r = requests.get(MP_TEST_URL, params={"_limit": 1, "_fields": "material_id"},
                             headers={"X-API-KEY": key, "User-Agent": USER_AGENT}, timeout=20)
        except requests.RequestException as exc:
            return {"ok": False, "message": f"could not reach the Materials Project: {type(exc).__name__}"}
        if r.status_code == 200:
            return {"ok": True, "message": "the Materials Project accepted the key"}
        if r.status_code in (401, 403):
            return {"ok": False, "message": "the Materials Project refused the key (HTTP %d)" % r.status_code}
        return {"ok": False, "message": f"the Materials Project answered HTTP {r.status_code}; try again later"}


def _pump(proc: subprocess.Popen, job: Job, log_fh, mask: Callable[[str], str]) -> None:
    """Read the child's output: progress lines update the job, the rest go to its log."""
    assert proc.stdout is not None
    pending = ""
    while True:
        chunk = proc.stdout.read1(65536) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
        if not chunk:
            break
        pending += chunk.decode("utf-8", errors="replace")
        *lines, pending = re.split(r"\r\n|\r|\n", pending)
        for line in lines:
            _line(line, job, log_fh, mask)
    if pending:
        _line(pending, job, log_fh, mask)


def _line(line: str, job: Job, log_fh, mask: Callable[[str], str]) -> None:
    record = parse_progress(line)
    if record is not None:
        job.progress(record)
        return
    text = mask(ANSI_RE.sub("", line).rstrip())
    if not text.strip():
        return
    log_fh.write(text + "\n")
    log_fh.flush()
    job.add_line(text[:1000])


# ------------------------------------------------------------------------------------- http handler
class Handler(http.server.BaseHTTPRequestHandler):
    server_version = f"umgen/{__version__}"
    app: App
    allowed_hosts: frozenset[str]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - signature of the base class
        log.debug("%s %s", self.address_string(), format % args)

    # ------------------------------------------------------------ plumbing
    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        return host in self.allowed_hosts

    def _origin_ok(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True
        return (urlsplit(origin).netloc or "").lower() in self.allowed_hosts

    def _send(self, status: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, data: Any) -> None:
        self._send(status, json.dumps(data, default=str).encode("utf-8"), "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def _guard(self, api: bool) -> bool:
        if not self._host_ok():
            self._send(421, b"This server answers only requests addressed to it by name.", "text/plain; charset=utf-8")
            return False
        if api:
            token = self.headers.get(TOKEN_HEADER) or ""
            if not secrets.compare_digest(token.encode(), self.app.token.encode()):
                self._error(403, "missing or wrong token: reload the page")
                return False
        return True

    def _body(self) -> dict[str, Any] | None:
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            self._error(415, "send JSON")
            return None
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if not 0 <= length <= MAX_BODY:
            self._error(413, "request too large")
            return None
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self._error(400, "not valid JSON")
            return None
        if not isinstance(data, dict):
            self._error(400, "send a JSON object")
            return None
        return data

    # ------------------------------------------------------------ routes
    def do_GET(self) -> None:  # noqa: N802 - name fixed by the base class
        url = urlsplit(self.path)
        api = url.path.startswith("/api/")
        if not self._guard(api):
            return
        query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        try:
            if url.path in ("/", "/index.html"):
                return self._page()
            if url.path == "/data.json":
                return self._send(200, self.app.bundle_bytes(), "application/json; charset=utf-8")
            if url.path == "/api/state":
                return self._json(200, self.app.state())
            if url.path == "/api/job":
                job = self.app.job
                since = int(query.get("since", "0") or 0)
                return self._json(200, {"job": job.snapshot(since) if job else None})
            if url.path == "/api/file":
                return self._file(query)
        except ValueError as exc:
            return self._error(400, str(exc))
        self._error(404, "not found") if api else self._send(404, b"not found", "text/plain; charset=utf-8")

    do_HEAD = do_GET

    def do_POST(self) -> None:  # noqa: N802
        url = urlsplit(self.path)
        if not self._guard(True):
            return
        if not self._origin_ok():
            return self._error(403, "request from another site")
        body = self._body()
        if body is None:
            return
        try:
            if url.path == "/api/jobs":
                job = self.app.start(self.app.build_job(body))
                return self._json(200, {"job": job.snapshot(0)})
            if url.path == "/api/job/cancel":
                job = self.app.cancel()
                return self._json(200, {"job": job.snapshot() if job else None})
            if url.path == "/api/settings":
                key = body.get("mp_api_key")
                if key is not None:
                    key = str(key).strip()
                    if key and not MP_KEY_RE.match(key):
                        return self._error(400, "that does not look like a Materials Project API key "
                                                "(letters and digits, about 32 of them)")
                    self.app.settings.save({"mp_api_key": key or None})
                return self._json(200, {"keys": self.app.settings.status()})
            if url.path == "/api/settings/test":
                return self._json(200, self.app.test_mp_key())
        except RuntimeError as exc:
            return self._error(409, str(exc))
        except ValueError as exc:
            return self._error(400, str(exc))
        self._error(404, "not found")

    def _page(self) -> None:
        text = self.app.page.read_text(encoding="utf-8")
        tag = f'<meta name="umgen-token" content="{self.app.token}">'
        text = text.replace('<meta charset="utf-8">', '<meta charset="utf-8">\n' + tag, 1)
        self._send(200, text.encode("utf-8"), "text/html; charset=utf-8",
                   {"Content-Security-Policy": "frame-ancestors 'none'"})

    def _file(self, query: dict[str, str]) -> None:
        run_dir = self.app.run_dir(query.get("run"))
        rel = query.get("path", "")
        target = (run_dir / rel).resolve()
        if target != run_dir and run_dir not in target.parents:
            raise ValueError("outside the run")
        if target.is_file():
            data = target.read_bytes()
            ctype = "text/plain; charset=utf-8" if target.suffix in (".md", ".csv", ".cif", ".txt", ".in") \
                else "application/octet-stream"
            return self._send(200, data, ctype, {"Content-Disposition": f'attachment; filename="{target.name}"'})
        if not target.is_dir():
            raise ValueError("no such file")
        buf = io.BytesIO()
        total = 0
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(target.rglob("*")):
                if not path.is_file() or path.name in ("checkpoint.jsonl",) or path.name.endswith(".tmp"):
                    continue
                total += path.stat().st_size
                if total > MAX_ZIP_BYTES:
                    raise ValueError("the folder is too large to download from the page")
                zf.write(path, (Path(target.name) / path.relative_to(target)).as_posix())
        name = f"{run_dir.name}.zip" if target == run_dir else f"{target.name}.zip"
        self._send(200, buf.getvalue(), "application/zip", {"Content-Disposition": f'attachment; filename="{name}"'})


# ---------------------------------------------------------------------------------------------- helpers
def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _rel(path: Path, root: Path) -> str:
    """``path`` relative to ``root`` when it is inside it (shorter commands in the report), else absolute."""
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return str(Path(path).resolve())


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _int(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a whole number")
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a whole number") from None
    if isinstance(value, float) and value != number:
        raise ValueError(f"{name} must be a whole number")
    if not lo <= number <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return number


def _float(value: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None
    if not lo <= number <= hi:
        raise ValueError(f"{name} must be between {lo:g} and {hi:g}")
    return number


def _cid(value: Any) -> str:
    if not isinstance(value, str) or not CID_RE.match(value):
        raise ValueError("not a candidate id")
    return value


PARENT_WORDS = {"all": "all parents", "metal": "metallic parents", "intermetallic": "intermetallic parents"}


def _run_label(p: dict[str, Any]) -> str:
    words = PARENT_WORDS[p["parents"]] + (", no magnetic elements" if p["no_magnetic"] else "")
    return f"Seed {p['seed']} · {words} · {p['n']:,} draws"


def allowed_hosts(port: int, extra: list[str] | tuple[str, ...] = ()) -> frozenset[str]:
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
    for h in extra:
        h = h.strip().lower()
        if h:
            hosts.add(h)
            if ":" not in h.split("]")[-1]:
                hosts.add(f"{h}:{port}")
    name, domain = os.environ.get("CODESPACE_NAME"), os.environ.get("GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN")
    if os.environ.get("CODESPACES") and name and domain:
        hosts.add(f"{name}-{port}.{domain}".lower())
    return frozenset(hosts)


def make_server(app: App, port: int, extra_hosts: list[str] | tuple[str, ...] = (), tries: int = 20):
    """Bind 127.0.0.1 on ``port`` or the next free one. Returns the server; its port is ``server_port``."""
    last: OSError | None = None
    for candidate in range(port, port + tries) if port else (0,):
        handler = type("BoundHandler", (Handler,), {"app": app, "allowed_hosts": frozenset()})
        try:
            server = http.server.ThreadingHTTPServer(("127.0.0.1", candidate), handler)
        except OSError as exc:
            last = exc
            continue
        handler.allowed_hosts = allowed_hosts(server.server_port, extra_hosts)   # port 0: the one the system chose
        server.daemon_threads = True
        return server
    raise OSError(f"no free port from {port} to {port + tries - 1}: {last}")


def in_wsl() -> bool:
    """True inside Windows' Subsystem for Linux, where the browser to open is the Windows one."""
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8", errors="replace").lower()
    except OSError:
        return False


def open_in_browser(url: str) -> None:
    """Open ``url`` in the user's browser: the Windows browser from WSL, the default one elsewhere."""
    if in_wsl():
        for cmd in (["cmd.exe", "/c", "start", "", url], ["explorer.exe", url]):
            try:
                subprocess.Popen(cmd, cwd="/mnt/c" if Path("/mnt/c").is_dir() else None,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
            except OSError:
                continue
    try:
        webbrowser.open(url)
    except Exception:  # noqa: BLE001 - no browser is not an error; the address is printed
        pass


def serve(cache_dir: Path, results_dir: Path, port: int = 8765, open_browser: bool = False,
          extra_hosts: list[str] | tuple[str, ...] = ()) -> int:
    app = App(cache_dir, results_dir)
    server = make_server(app, port, extra_hosts)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"umgen is running. Open {url} in your web browser.", flush=True)
    print("Keep this window open while you use the page; press Ctrl+C here to stop.", flush=True)
    if open_browser:
        threading.Timer(0.8, open_in_browser, args=(url,)).start()
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("stopping", flush=True)
    finally:
        app.shutdown()
        server.server_close()
    return 0


__all__ = ["App", "Handler", "Job", "Settings", "allowed_hosts", "make_server", "serve"]
