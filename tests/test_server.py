"""Tests of the local server behind the page's Run button (``umgen serve``): who may talk to it, which jobs it
accepts, how it runs them and reports their progress, how it keeps keys, and the files it hands out.
The jobs here run a stand-in script instead of umgen, so nothing is downloaded or relaxed."""
from __future__ import annotations

import http.client
import io
import json
import os
import stat
import sys
import textwrap
import threading
import time
import zipfile
from pathlib import Path

import pytest

from umgen import cli, progress, server
from umgen.procs import pool_context

from test_parents import _write_run

SECRET = "abcdEFGH1234abcdEFGH1234abcdEFGH"


# --------------------------------------------------------------------------------------------- helpers
@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.delenv("MP_API_KEY", raising=False)
    monkeypatch.delenv("CODESPACES", raising=False)
    results = tmp_path / "results"
    _write_run(results / "seed-1", 1, "all")
    _write_run(results / "seed-2-metal", 2, "metal")
    return server.App(tmp_path / "cache", results, root=tmp_path)


@pytest.fixture
def live(app):
    srv = server.make_server(app, 0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield app, srv.server_port
    srv.shutdown()
    srv.server_close()


def request(port, method, path, body=None, headers=None, host=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    hdrs = {"Host": host or f"127.0.0.1:{port}"}
    hdrs.update(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        hdrs.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=data, headers=hdrs)
    res = conn.getresponse()
    payload = res.read()
    conn.close()
    return res.status, dict(res.getheaders()), payload


def api(port, app, method, path, body=None, **kw):
    headers = {server.TOKEN_HEADER: app.token, **kw.pop("headers", {})}
    status, hdrs, payload = request(port, method, path, body, headers, **kw)
    return status, json.loads(payload) if payload else None


def fake_umgen(tmp_path, body: str) -> list[str]:
    script = tmp_path / "fake_umgen.py"
    script.write_text("import sys, time, json\n" + textwrap.dedent(body))
    return [sys.executable, str(script)]


def wait(app, timeout=30.0):
    t0 = time.time()
    while app.job and app.job.state in ("starting", "running"):
        if time.time() - t0 > timeout:
            raise AssertionError("job did not finish")
        time.sleep(0.05)
    return app.job


# --------------------------------------------------------------------------------------------- access
def test_requests_for_another_host_name_are_refused(live):
    app, port = live
    assert request(port, "GET", "/")[0] == 200
    assert request(port, "GET", "/", host=f"localhost:{port}")[0] == 200
    for host in ("evil.example", f"evil.example:{port}", "127.0.0.1:1"):   # DNS rebinding or a wrong port
        assert request(port, "GET", "/", host=host)[0] == 421
        assert request(port, "GET", "/data.json", host=host)[0] == 421


def test_api_needs_the_token_written_into_the_page(live):
    app, port = live
    status, headers, page = request(port, "GET", "/")
    assert f'<meta name="umgen-token" content="{app.token}">' in page.decode()
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"] and headers["X-Frame-Options"] == "DENY"
    assert request(port, "GET", "/api/state")[0] == 403
    assert request(port, "GET", "/api/state", headers={server.TOKEN_HEADER: "wrong"})[0] == 403
    assert api(port, app, "GET", "/api/state")[0] == 200
    assert request(port, "POST", "/api/jobs", {"kind": "index"})[0] == 403


def test_posts_from_another_site_or_not_json_are_refused(live):
    app, port = live
    status, body = api(port, app, "POST", "/api/settings", {"mp_api_key": SECRET},
                       headers={"Origin": "https://evil.example"})
    assert status == 403 and "another site" in body["error"]
    status, _, _ = request(port, "POST", "/api/settings", None,
                           {server.TOKEN_HEADER: app.token, "Content-Type": "text/plain", "Content-Length": "2"})
    assert status == 415
    assert api(port, app, "POST", "/api/settings", {"mp_api_key": SECRET},
               headers={"Origin": f"http://127.0.0.1:{port}"})[0] == 200


def test_allowed_hosts_include_extra_names_and_the_codespace_address(monkeypatch):
    monkeypatch.setenv("CODESPACES", "true")
    monkeypatch.setenv("CODESPACE_NAME", "fluffy-space-xyz")
    monkeypatch.setenv("GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN", "app.github.dev")
    hosts = server.allowed_hosts(8765, ["My-Box.local"])
    assert {"127.0.0.1:8765", "localhost:8765", "my-box.local", "my-box.local:8765",
            "fluffy-space-xyz-8765.app.github.dev"} <= hosts
    assert "fluffy-space-xyz-8766.app.github.dev" not in hosts


# --------------------------------------------------------------------------------------------- state and data
def test_state_lists_runs_and_set_up_without_secrets(live):
    app, port = live
    app.settings.save({"mp_api_key": SECRET})
    status, state = api(port, app, "GET", "/api/state")
    assert status == 200
    assert [r["key"] for r in state["runs"]] and {r["key"] for r in state["runs"]} == {"seed-1", "seed-2-metal"}
    assert state["keys"] == {"mp_api_key": "saved"}
    assert state["setup"]["mp_index"]["ok"] is False and state["setup"]["eph"]["expected"] == 93
    assert SECRET not in json.dumps(state)


def test_data_json_bundles_every_finished_run(live):
    app, port = live
    status, headers, body = request(port, "GET", "/data.json")
    data = json.loads(body)
    assert status == 200 and data["bundle"] == 1
    assert {r["key"] for r in data["runs"]} == {"seed-1", "seed-2-metal"}
    (app.results_dir / "seed-1" / "run.json").unlink()        # no longer finished: left out
    assert {r["key"] for r in json.loads(request(port, "GET", "/data.json")[2])["runs"]} == {"seed-2-metal"}


def test_settings_file_is_private_and_bad_keys_are_refused(live):
    app, port = live
    assert api(port, app, "POST", "/api/settings", {"mp_api_key": "not a key; rm -rf"})[0] == 400
    assert api(port, app, "POST", "/api/settings", {"mp_api_key": SECRET})[1] == {"keys": {"mp_api_key": "saved"}}
    path = app.cache_dir / "settings.json"
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert app.settings.env() == {"MP_API_KEY": SECRET}
    assert api(port, app, "POST", "/api/settings", {"mp_api_key": ""})[1] == {"keys": {"mp_api_key": "none"}}
    assert app.settings.env() == {}


# --------------------------------------------------------------------------------------------- building jobs
def test_run_jobs_become_checked_umgen_arguments(app):
    job = app.build_job({"kind": "run", "n": 50, "seed": 7, "parents": "metal", "no_magnetic": True,
                         "exclude": ["Pb"], "phonons_top": 3, "workers": 1, "sources": ["mp", "alexandria"]})
    args = job.steps[0]
    assert args[:2] == ["run", "--n"] and job.run_key == "seed-7-metal"
    assert args[args.index("--parents") + 1] == "metal"
    assert args[args.index("--exclude") + 1] == "magnetic,Pb"
    assert args[args.index("--sources") + 1] == "mp,alexandria"
    assert args[args.index("--out") + 1] == "results/seed-7-metal"
    assert "--phonons-by" not in args                     # "auto": the CLI picks tc for metallic parents
    assert job.label == "Seed 7 · metallic parents, no magnetic elements · 50 draws"


@pytest.mark.parametrize("body, message", [
    ({"kind": "rm"}, "unknown job kind"),
    ({"kind": "run", "n": 0}, "draws"),
    ({"kind": "run", "n": "400; ls"}, "whole number"),
    ({"kind": "run", "seed": 1.5}, "whole number"),
    ({"kind": "run", "parents": "--force"}, "parents"),
    ({"kind": "run", "exclude": ["Xx"]}, "element"),
    ({"kind": "run", "exclude": ["-rf"]}, "element"),
    ({"kind": "run", "sources": ["mp", "evil"]}, "sources"),
    ({"kind": "run", "workers": 10_000}, "workers"),
    ({"kind": "run", "ehull": 3}, "hull limit"),
    ({"kind": "recheck", "run": "../../etc"}, "run name"),
    ({"kind": "recheck", "run": "missing"}, "no run"),
    ({"kind": "qe", "run": "seed-1", "cid": "a b;c"}, "candidate"),
    ({"kind": "phonons", "run": "seed-1", "by": "magic"}, "tc or hull"),
])
def test_bad_job_requests_are_refused(app, body, message):
    with pytest.raises(ValueError, match=message):
        app.build_job(body)


def test_new_runs_never_overwrite_an_existing_folder(app):
    first = app.build_job({"kind": "run", "seed": 1})
    assert first.run_key == "seed-1-2"
    (app.results_dir / "seed-1-2").mkdir()
    assert app.build_job({"kind": "run", "seed": 1}).run_key == "seed-1-3"


def test_post_run_jobs_point_at_the_run(app):
    assert app.build_job({"kind": "recheck", "run": "seed-1", "failed": True}).steps == [
        ["recheck", "results/seed-1", "--failed"]]
    assert app.build_job({"kind": "phonons", "run": "seed-1", "cids": ["s1-a"]}).steps == [
        ["phonons", "results/seed-1", "--cid", "s1-a"]]
    assert app.build_job({"kind": "qe", "run": "seed-1", "cid": "s1-a"}).steps == [
        ["eph", "qe", "results/seed-1", "s1-a", "--out", os.path.join("results/seed-1", "qe")]]
    steps = app.build_job({"kind": "eph_setup"}).steps
    assert steps[0][:2] == ["eph", "data"] and steps[-1][:2] == ["eph", "train"]


# --------------------------------------------------------------------------------------------- running jobs
def test_a_job_reports_progress_and_masks_keys(app, tmp_path):
    app.settings.save({"mp_api_key": SECRET})
    app.python = fake_umgen(tmp_path, f"""
        import os
        print("cache", sys.argv[1:3])
        print("key is", os.environ.get("MP_API_KEY"))
        print("\\x1b[32mcoloured\\x1b[0m line", flush=True)
        for i in range(5):
            print('@@umgen ' + json.dumps({{"stage": "relax", "done": i, "total": 4, "note": "x" if i == 0 else None}}), file=sys.stderr, flush=True)
            time.sleep(0.05)
        print('@@umgen {{"stage": "report"}}', file=sys.stderr, flush=True)
        print("done")
    """)
    job = app.start(app.build_job({"kind": "index"}))
    job = wait(app)
    assert job.state == "done" and job.returncode == 0
    lines = [t for _, t in job.lines]
    assert any("key is ****" in t for t in lines) and not any(SECRET in t for t in lines)
    assert "coloured line" in lines
    assert not any(t.startswith("@@umgen") for t in lines)
    snap = job.snapshot(0)
    assert [s["stage"] for s in snap["stages"]] == ["relax", "report"]
    relax = snap["stages"][0]
    assert (relax["done"], relax["total"]) == (4, 4) and relax["note"] is None
    log_text = "".join(p.read_text() for p in app.log_dir.glob("*.log"))
    assert SECRET not in log_text and "key is ****" in log_text


def test_a_failing_job_says_why_and_one_job_runs_at_a_time(app, tmp_path):
    app.python = fake_umgen(tmp_path, """
        time.sleep(0.5)
        print("error: the Materials Project refused the key (HTTP 401)", file=sys.stderr)
        sys.exit(1)
    """)
    app.start(app.build_job({"kind": "index"}))
    with pytest.raises(RuntimeError, match="another job"):
        app.start(app.build_job({"kind": "index"}))
    job = wait(app)
    assert job.state == "failed" and "HTTP 401" in job.snapshot()["error"]


def test_chained_steps_stop_at_the_first_failure(app, tmp_path):
    app.python = fake_umgen(tmp_path, """
        print("step", sys.argv[3:5])
        sys.exit(1 if sys.argv[4] == "data" else 0)
    """)
    app.start(server.Job("eph_setup", "x", [["eph", "data"], ["eph", "train"]]))
    job = wait(app)
    assert job.state == "failed"
    assert any("'data'" in t for _, t in job.lines) and not any("'train'" in t for _, t in job.lines)


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_stop_ends_the_job_and_its_workers(app, tmp_path):
    marker = tmp_path / "child.pid"
    app.python = fake_umgen(tmp_path, f"""
        import subprocess
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        open({str(marker)!r}, "w").write(str(child.pid))
        print("working", flush=True)
        time.sleep(60)
    """)
    app.start(app.build_job({"kind": "index"}))
    t0 = time.time()
    while not marker.exists() and time.time() - t0 < 10:
        time.sleep(0.05)
    app.cancel()
    job = wait(app, timeout=40)
    assert job.state == "cancelled"
    child = int(marker.read_text())
    t0 = time.time()
    while _alive(child) and time.time() - t0 < 10:
        time.sleep(0.1)
    assert not _alive(child)


def _alive(pid: int) -> bool:
    """True while ``pid`` runs; a zombie waiting for a parent to collect it counts as ended."""
    stat_file = Path(f"/proc/{pid}/stat")
    if stat_file.parent.parent.is_dir() and Path("/proc/self").exists():
        try:
            return stat_file.read_text().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
        except (OSError, IndexError):
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_run_started_from_the_page_records_how_to_resume_it(app, tmp_path):
    app.python = fake_umgen(tmp_path, "sys.exit(1)")
    job = app.start(app.build_job({"kind": "run", "seed": 9, "n": 20, "workers": 1}))
    wait(app)
    record = json.loads((app.results_dir / job.run_key / server.JOB_FILE).read_text())
    assert record["params"]["seed"] == 9 and record["params"]["n"] == 20
    (app.results_dir / job.run_key / "checkpoint.jsonl").write_text("{}\n")
    runs = {r["key"]: r for r in app.list_runs()}
    assert runs["seed-9"]["interrupted"] and runs["seed-9"]["resumable"]
    resumed = app.build_job({"kind": "resume", "run": "seed-9"})
    assert resumed.steps[0][-1] == "--resume" and resumed.run_key == "seed-9"
    assert resumed.steps[0][resumed.steps[0].index("--n") + 1] == "20"


# --------------------------------------------------------------------------------------------- files
def test_run_files_download_as_a_zip_and_stay_inside_the_run(live):
    app, port = live
    (app.results_dir / "seed-1" / "checkpoint.jsonl").write_text("{}\n")
    status, headers, body = request(port, "GET", "/api/file?run=seed-1&path=", headers={server.TOKEN_HEADER: app.token})
    assert status == 200 and headers["Content-Type"] == "application/zip"
    names = zipfile.ZipFile(io.BytesIO(body)).namelist()
    assert "seed-1/run.json" in names and "seed-1/checkpoint.jsonl" not in names
    status, headers, body = request(port, "GET", "/api/file?run=seed-1&path=run.json",
                                    headers={server.TOKEN_HEADER: app.token})
    assert status == 200 and json.loads(body)["config"]["seed"] == 1
    for bad in ("run=seed-1&path=../seed-2-metal/run.json", "run=..&path=", "run=seed-1&path=/etc/passwd"):
        assert request(port, "GET", "/api/file?" + bad, headers={server.TOKEN_HEADER: app.token})[0] == 400
    assert request(port, "GET", "/api/file?run=seed-1&path=")[0] == 403


# --------------------------------------------------------------------------------------------- pieces
def test_progress_lines_only_when_asked_and_never_too_many(monkeypatch, capsys):
    monkeypatch.delenv("UMGEN_PROGRESS", raising=False)
    progress.emit("relax", 1, 10)
    assert capsys.readouterr().err == ""
    monkeypatch.setenv("UMGEN_PROGRESS", "1")
    progress._last.clear()
    for i in range(50):
        progress.emit("relax", i, 49)
    lines = capsys.readouterr().err.splitlines()
    records = [progress.parse(line) for line in lines]
    assert records[0] == {"stage": "relax", "done": 0, "total": 49}
    assert records[-1] == {"stage": "relax", "done": 49, "total": 49}
    assert len(lines) < 10
    assert progress.parse("12:00 INFO relaxed 3/4") is None and progress.parse("@@umgen [1]") is None


def test_spawn_pools_work_for_the_coupling_descriptors(monkeypatch):
    """Windows and macOS start pool workers with spawn; the descriptor pool must work that way too."""
    from pymatgen.core import Lattice, Structure

    from umgen.eph import model
    from umgen.eph.alexandria import compact_structure

    monkeypatch.setenv("UMGEN_MP_START", "spawn")
    assert pool_context().get_start_method() == "spawn"
    s = Structure(Lattice.cubic(4.1), ["Nb", "N"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    X, ok = model.feature_matrix([compact_structure(s.as_dict())] * 6, workers=2, chunk=1)
    assert ok.all() and X.shape[0] == 6


def test_cli_serve_and_phonon_ids(monkeypatch, tmp_path):
    calls = {}
    monkeypatch.setattr(server, "serve", lambda cache, results, **kw: calls.setdefault("serve", (results, kw)) and 0)
    assert cli.main(["--cache-dir", str(tmp_path), "serve", "--port", "9000", "--allow-host", "box.local"]) == 0
    results, kw = calls["serve"]
    assert results == Path("results") and kw == {"port": 9000, "open_browser": False, "extra_hosts": ["box.local"]}
    import umgen.pipeline as pipeline

    def fake(run_dir, cache_dir, top, by, progress=None, cids=None):
        calls["phonons"] = cids
        return {"checked": 0, "results": {}}
    monkeypatch.setattr(pipeline, "add_phonon_checks", fake)
    cli.main(["--cache-dir", str(tmp_path), "phonons", str(tmp_path), "--cid", "a", "--cid", "B2O3"])
    assert calls["phonons"] == ["a", "B2O3"]
