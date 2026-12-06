#!/usr/bin/env python3
"""3.1.4 structural check: harness / overlays / reference layout (no GPU, no Docker)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _must(path: Path) -> Path:
    if not path.exists():
        raise AssertionError(f"missing {path.relative_to(ROOT)}")
    return path


def _must_text(path: Path, *needles: str) -> str:
    text = _must(path).read_text(encoding="utf-8")
    for needle in needles:
        if needle not in text:
            raise AssertionError(f"{path.relative_to(ROOT)} missing {needle!r}")
    return text


def main() -> int:
    harness = ROOT / "harness"
    overlays = ROOT / "overlays" / "qwen"
    reference = ROOT / "reference"

    # --- tree ---
    _must(harness / "README.md")
    _must(harness / "codec" / "verify_qwen_pd.py")
    _must(harness / "codec" / "verify_codec.py")
    _must(harness / "pd" / "launch_worker.sh")
    _must(harness / "pd" / "launch.py")
    _must(harness / "pd" / "entry_sglang.py")
    _must(harness / "pd" / "run_pd.py")
    _must(harness / "pd" / "configs" / "split_mixhq.json")
    _must(harness / "pd" / "configs" / "raw_disabled.json")
    _must(harness / "common" / "runtime.py")
    _must(harness / "common" / "collect.py")
    _must(harness / "common" / "qualify.py")
    _must(harness / "pd" / "clients" / "client_qwen.py")
    _must(harness / "pd" / "container.sh")
    _must(harness / "pd" / "run_e2e.sh")
    _must(harness / "pd" / "qwen_pd.env")
    _must(harness / "pd" / "analyze" / "analyze-length-sweep.py")  # optional but present
    _must(overlays / "README.md")
    _must(overlays / "MANIFEST.json")
    _must(overlays / "apply.py")
    _must(overlays / "tune" / "qwen_kv_tune.py")
    for bucket in (
        "qsa",
        "qsa-index-audit",
        "gdn",
        "moe",
        "hc",
        "prefill-tune",
        "profiling",
        "graphs",
    ):
        _must(overlays / bucket)
    _must(reference / "README.md")

    # --- README contracts ---
    _must_text(
        harness / "README.md",
        "Codec",
        "E2E",
        "raw",
        "SGLANG_KVSERVE_CONFIG",
        "overlays",
        "无 mount",
    )
    _must_text(overlays / "README.md", "overlays=on", "不进")
    _must_text(reference / "README.md", "FILE_MAP", "images")

    # --- container two-stage workflow (create once, exec the service) ---
    _must_text(
        harness / "pd" / "container.sh",
        "docker create",
        "docker exec",
        "entry_sglang",
        "ROCR_VISIBLE_DEVICES",
        "KVSERVE_PD_ROLE",
        "serve",
        "wait",
        "kill",
    )
    _must_text(
        harness / "README.md",
        "container.sh create",
        "container.sh wait",
        "run_e2e.sh all",
    )
    _must_text(
        harness / "pd" / "run_e2e.sh",
        "container.sh",
        "resolve_ib_ip",
        "cmd_up",
        "cmd_bench",
        "cmd_down",
    )
    env_file = _must_text(harness / "pd" / "qwen_pd.env", "KVSERVE_ENABLE=1", "SGLANG_KVSERVE_CONFIG=")
    assert "export " not in env_file, "--env-file must not contain export"

    # --- config JSON shape ---
    split = json.loads((harness / "pd" / "configs" / "split_mixhq.json").read_text())
    assert split.get("enable-compression-pipeline") is True
    assert "chunk_bytes" in split
    raw_cfg = json.loads((harness / "pd" / "configs" / "raw_disabled.json").read_text())
    assert raw_cfg.get("enable-compression-pipeline") is False

    # --- no mount markers in launch ---
    launch_sh = _must_text(
        harness / "pd" / "launch_worker.sh",
        "launch.py",
        "PYTHONPATH",
    )
    # Real docker -v mounts / FILE_MAP loaders must not be the launch path.
    assert "docker " not in launch_sh
    assert "FILE_MAP.json" not in launch_sh
    assert "bind-mount" not in launch_sh.lower() or "no" in launch_sh.lower()
    launch_py = _must_text(
        harness / "pd" / "launch.py",
        "import kvserve.sglang",
        "KVSERVE_HARNESS_MOUNT",
        "SGLANG_KVSERVE_CONFIG",
    )
    assert "KVSERVE_HARNESS_MOUNT" in launch_py
    run_pd = _must_text(
        harness / "pd" / "run_pd.py",
        "arm",
        "SGLANG_KVSERVE_CONFIG",
        "mount",
    )
    assert '"mount": False' in run_pd or "'mount': False" in run_pd

    # --- codec entry points at smoke ---
    verify = _must_text(
        harness / "codec" / "verify_qwen_pd.py",
        "smoke_profile_qwen.py",
    )
    assert "FILE_MAP" not in verify
    assert "/capture" not in verify

    # --- overlays manifest integrity + apply plan (no target tree needed) ---
    proc = subprocess.run(
        [sys.executable, str(overlays / "apply.py"), "--verify-manifest"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"overlays manifest: {proc.stderr or proc.stdout}")
    proc = subprocess.run(
        [sys.executable, str(overlays / "apply.py"), "--list-slots"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or "qsa-index-audit" not in proc.stdout:
        raise AssertionError(f"overlays slots: {proc.stderr or proc.stdout}")

    # --- pyproject optional marker ---
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "qwen-overlays" in pyproject

    # --- run_pd dry-run ---
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    with tempfile.TemporaryDirectory() as td:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "harness.pd.run_pd",
                "--arm",
                "lc",
                "--profile",
                "mixhq-qsa-pipeline",
                "--work-dir",
                td,
                "--dry-run",
            ],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(f"run_pd failed: {proc.stderr or proc.stdout}")
        plan_path = Path(td) / "harness_plan.json"
        assert plan_path.is_file(), plan_path
        plan = json.loads(plan_path.read_text())
        assert plan["scene"] == "pd"
        assert plan["arm"] == "lc"
        assert plan["mount"] is False
        assert plan["overlays"] == "off"
        assert Path(plan["sglang_kvserve_config"]).is_file()

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "harness.pd.run_pd",
                "--arm",
                "raw",
                "--work-dir",
                td,
                "--dry-run",
            ],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(f"run_pd raw failed: {proc.stderr or proc.stdout}")
        plan = json.loads(plan_path.read_text())
        assert plan["arm"] == "raw"

        # launch --print-env
        proc = subprocess.run(
            [sys.executable, str(harness / "pd" / "launch.py"), "--arm", "lc", "--print-env"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(f"launch --print-env failed: {proc.stderr or proc.stdout}")
        assert "KVSERVE_ENABLE=1" in proc.stdout
        assert "SGLANG_KVSERVE_CONFIG=" in proc.stdout
        assert "KVSERVE_HARNESS_MOUNT=0" in proc.stdout
        assert "QWEN_PD_LC=1" in proc.stdout
        assert "QWEN_PD_INT4_GDN=1" in proc.stdout
        assert "QWEN_PD_LC_TRACE=1" in proc.stdout

        # clients must not hardcode /capture or lab IPs
        clients = harness / "pd" / "clients"
        for name in (
            "client_qwen.py",
            "hotpot-client.py",
            "prefix_client.py",
            "coalesced_client.py",
        ):
            text = (clients / name).read_text(encoding="utf-8")
            assert "/capture" not in text, name
            assert "12.6.14." not in text, name
            assert "KVSERVE_PD_" in text or "resolve_data_file" in text or name == "coalesced_client.py"
        client_qwen = (clients / "client_qwen.py").read_text(encoding="utf-8")
        assert 'Tokenizer.from_file("/model/tokenizer.json")' not in client_qwen
        assert "tokenizer_path" in client_qwen
        assert "KVSERVE_MODEL_PATH" in client_qwen

        # resolve_data_file finds hotpot locally; prefix data via Release fallback
        sys.path.insert(0, str(clients))
        from paths import resolve_data_file  # type: ignore

        assert resolve_data_file("hotpotqa.jsonl").is_file()
        assert resolve_data_file("long-input-ids.json.gz").is_file()

        # collect + qualify against synthetic evidence
        work = Path(td) / "synth"
        work.mkdir()
        (work / "harness_plan.json").write_text(
            json.dumps(
                {
                    "scene": "pd",
                    "arm": "lc",
                    "profile": "mixhq-qsa-pipeline",
                    "mount": False,
                    "overlays": "off",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (work / "worker.log").write_text(
            "KVSERVE_ENABLE=1\nKVServe LC ready\nMooncakeLC connected\n",
            encoding="utf-8",
        )
        (work / "client.jsonl").write_text(
            json.dumps({"event": "request", "status": "ok", "warmup": False}) + "\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, "-m", "harness.common.collect", "--work-dir", str(work)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(f"collect failed: {proc.stderr or proc.stdout}")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "harness.common.qualify",
                "--work-dir",
                str(work),
                "--arm",
                "lc",
            ],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(f"qualify failed: {proc.stderr or proc.stdout}")
        q = json.loads((work / "harness_qualify.json").read_text())
        assert q["passed"] is True
        assert q["overlays"] == "off"

    print("check_harness_314: OK")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError as exc:
        print(f"check_harness_314: FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
