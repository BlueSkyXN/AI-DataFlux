"""真实 loopback HTTP 与临时 CSV；无需外部凭据，必须保持 integration 标记。"""

import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest


def test_smoke_cleanup_signals_children_even_after_bootloader_exits(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    module = runpy.run_path(str(root / ".github/scripts/smoke_workflow.py"))
    signals = []
    fake_os = SimpleNamespace(
        name="posix", killpg=lambda pid, sig: signals.append((pid, sig))
    )
    stop = module["stop_process"]
    monkeypatch.setitem(stop.__globals__, "os", fake_os)
    fake_signal = SimpleNamespace(SIGTERM=15, SIGKILL=9)
    monkeypatch.setitem(stop.__globals__, "signal", fake_signal)
    process = SimpleNamespace(pid=1234, wait=lambda timeout: 0)
    stop(process)
    assert signals == [(1234, fake_signal.SIGTERM), (1234, fake_signal.SIGKILL)]


def test_smoke_cleanup_uses_taskkill_tree_on_windows(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    stop = runpy.run_path(str(root / ".github/scripts/smoke_workflow.py"))[
        "stop_process"
    ]
    calls = []
    monkeypatch.setitem(stop.__globals__, "os", SimpleNamespace(name="nt"))
    monkeypatch.setitem(
        stop.__globals__,
        "subprocess",
        SimpleNamespace(run=lambda args, **kwargs: calls.append(args)),
    )
    stop(SimpleNamespace(pid=1234, poll=lambda: None, wait=lambda timeout: 0))
    assert calls == [["taskkill", "/PID", "1234", "/T", "/F"]]


def test_smoke_failure_collects_late_trace_without_printing_log(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    module = runpy.run_path(str(root / ".github/scripts/smoke_workflow.py"))
    describe = module["_failure_summary"]
    error = HTTPError("http://localhost/api/v1/jobs/" + "a" * 36, 500, "", {}, None)
    path = tmp_path / "gui.log"
    waits = []
    with path.open("wb") as writer:
        writer.write(b"private startup message\n" * 2000)
        writer.flush()

        def late_trace(delay):
            waits.append(delay)
            writer.write(
                b"Traceback (most recent call last):\r\n"
                b'  File "C:\\private\\server.py", line 991, in api_v1_get_job\r\n'
                b'  File "C:\\private\\io.py", line 59, in read_json\r\n'
                b"PermissionError: [WinError 32] private filename and payload\r\n"
            )
            writer.flush()

        monkeypatch.setitem(
            describe.__globals__, "time", SimpleNamespace(sleep=late_trace)
        )
        result = describe(error, [writer])
    assert len(waits) == 1
    assert result == {
        "stage": "job_status",
        "http": 500,
        "gui": {
            "exception": "PermissionError",
            "WinError": 32,
            "frames": ["api_v1_get_job:991", "read_json:59"],
        },
    }
    assert "private" not in json.dumps(result)


@pytest.mark.parametrize("status", [404, 500])
def test_smoke_diagnostic_wait_is_bounded_and_only_for_server_errors(
    tmp_path, monkeypatch, status
):
    root = Path(__file__).resolve().parents[2]
    module = runpy.run_path(str(root / ".github/scripts/smoke_workflow.py"))
    describe = module["_failure_summary"]
    waits = []
    monkeypatch.setitem(
        describe.__globals__, "time", SimpleNamespace(sleep=waits.append)
    )
    error = HTTPError("http://localhost/test", status, "", {}, None)
    with (tmp_path / "gui.log").open("wb") as writer:
        writer.write(b"private content\xff\n")
        writer.flush()
        result = describe(error, [writer])
    assert result == {"stage": "http", "http": status}
    if status == 500:
        assert 0 < sum(waits) <= 0.5
    else:
        assert not waits


@pytest.mark.integration
@pytest.mark.parametrize("separate", [False, True])
def test_control_worker_gateway_csv_and_cli_round_trip(separate):
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            sys.executable,
            str(root / ".github/scripts/smoke_workflow.py"),
            *(["--separate-worker"] if separate else []),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"result": "PASS"' in result.stdout
