"""Security & integrity certification tests for QWN models, gateway, and DLL loading."""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
C_DIR = ROOT / "c"
if str(C_DIR) not in sys.path:
    sys.path.insert(0, str(C_DIR))

from model_acquisition import AcquisitionError, convert_to_qwn, sha256_file, verify_qwn_integrity

QWNRUN = C_DIR / ("qwnrun.exe" if os.name == "nt" else "qwnrun")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_valid_tiny_qwn(dirpath: Path, name: str = "model.qwn") -> tuple[Path, str]:
    src = dirpath / "weights.safetensors"
    meta = json.dumps({"weight": {"dtype": "F32", "shape": [1, 32], "data_offsets": [0, 128]}}).encode()
    src.write_bytes(len(meta).to_bytes(8, "little") + meta + bytes(128))
    dst = dirpath / name
    manifest = convert_to_qwn(src, dst, "q4_0")
    return dst, manifest["output_sha256"]


def _flip_payload_byte(qwn_path: Path) -> None:
    data = bytearray(qwn_path.read_bytes())
    # Keep the 4 KiB header intact and tamper inside tensor payload region.
    idx = min(len(data) - 16, 4096 + 8)
    data[idx] ^= 0x5A
    qwn_path.write_bytes(data)


def _post_json(url: str, body: dict):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class SecurityIntegrityTest(unittest.TestCase):
    def test_verify_qwn_integrity_rejects_payload_tamper_and_corrupt_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            qwn, expected = _make_valid_tiny_qwn(d)
            res = verify_qwn_integrity(qwn)
            self.assertEqual(res["sha256"], expected)
            self.assertTrue(res["integrity_verified"])

            # Flip 1 byte in payload -> must fail closed even though header/size match
            _flip_payload_byte(qwn)
            with self.assertRaises(AcquisitionError) as ctx:
                verify_qwn_integrity(qwn)
            self.assertIn("SHA-256 mismatch", str(ctx.exception))

            # Corrupted sidecar manifest -> must fail closed, never bypass
            manifest_path = qwn.with_name(qwn.name + ".manifest.json")
            manifest_path.write_text("{corrupt-json", encoding="utf-8")
            with self.assertRaises(AcquisitionError):
                verify_qwn_integrity(qwn)

    def test_native_qwnrun_rejects_tampered_manifest_model_and_blocks_silent_bypass(self):
        if not QWNRUN.is_file():
            self.skipTest("qwnrun binary missing")
        smol = ROOT / "experiments" / "results" / "smollm2_135m_q8_0.qwn"
        if not smol.is_file():
            self.skipTest("smollm2_135m_q8_0.qwn not present")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            copy_qwn = d / "smol_copy.qwn"
            shutil.copy2(smol, copy_qwn)
            real_hash = sha256_file(copy_qwn)
            manifest = copy_qwn.with_name(copy_qwn.name + ".manifest.json")
            manifest.write_text(json.dumps({"output_sha256": real_hash}) + "\n", encoding="utf-8")

            # Valid manifest opens cleanly and verifies hash
            ok = subprocess.run(
                [str(QWNRUN), str(copy_qwn), "Hi", "2", "128", "--backend", "cpu", "--thinking", "none"],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)

            # Tamper payload byte -> qwnrun MUST refuse to run
            _flip_payload_byte(copy_qwn)
            bad = subprocess.run(
                [str(QWNRUN), str(copy_qwn), "Hi", "2", "128", "--backend", "cpu", "--thinking", "none"],
                capture_output=True, text=True, timeout=60,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("SHA-256", bad.stderr)

            # Attempt to bypass via QWANTO_VERIFY_SHA256=0 -> must fail closed
            env = dict(os.environ)
            env["QWANTO_VERIFY_SHA256"] = "0"
            bypass = subprocess.run(
                [str(QWNRUN), str(copy_qwn), "Hi", "2", "128", "--backend", "cpu", "--thinking", "none"],
                env=env, capture_output=True, text=True, timeout=60,
            )
            self.assertNotEqual(bypass.returncode, 0)
            self.assertIn("bypass", bypass.stderr)

    def test_gateway_load_blocks_path_traversal_and_tampered_model_and_emits_sse_headers(self):
        smol = ROOT / "experiments" / "results" / "smollm2_135m_q8_0.qwn"
        if not smol.is_file() or not QWNRUN.is_file():
            self.skipTest("qwnrun or smollm2_135m_q8_0.qwn unavailable")

        port = _free_port()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            d = Path(td)
            valid_copy = d / "valid.qwn"
            shutil.copy2(smol, valid_copy)
            valid_sha = sha256_file(valid_copy)
            valid_copy.with_name(valid_copy.name + ".manifest.json").write_text(
                json.dumps({"output_sha256": valid_sha}), encoding="utf-8"
            )
            tampered_copy = d / "tampered.qwn"
            shutil.copy2(smol, tampered_copy)
            tampered_copy.with_name(tampered_copy.name + ".manifest.json").write_text(
                json.dumps({"output_sha256": valid_sha}), encoding="utf-8"
            )
            _flip_payload_byte(tampered_copy)

            outside_dir = Path(tempfile.mkdtemp(prefix="qwn_outside_"))
            outside_qwn = outside_dir / "outside.qwn"
            shutil.copy2(valid_copy, outside_qwn)

            env = dict(os.environ)
            env["QWANTO_DISABLE_SETTINGS"] = "1"
            env["QWANTO_MODEL_ROOT"] = str(d)
            env["QWANTO_VERIFIED_MODELS_FILE"] = str(d / "verified.json")
            srv = subprocess.Popen(
                [sys.executable, str(C_DIR / "openai_server.py"),
                 "--model", str(valid_copy), "--backend", "qwn",
                 "--host", "127.0.0.1", "--port", str(port)],
                cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            base = f"http://127.0.0.1:{port}"
            try:
                deadline = time.time() + 30
                while time.time() < deadline:
                    try:
                        with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                            if r.status == 200:
                                break
                    except Exception:
                        time.sleep(0.2)

                # 1. Path traversal / outside MODEL_ROOT rejected with HTTP 403
                with self.assertRaises(urllib.error.HTTPError) as ctx403:
                    _post_json(f"{base}/v1/qwanto/load", {"model_path": str(outside_qwn)})
                self.assertEqual(ctx403.exception.code, 403)

                # 2. Tampered model rejected by /v1/qwanto/models/verify
                st, vdata = _post_json(f"{base}/v1/qwanto/models/verify", {"path": str(tampered_copy)})
                self.assertEqual(st, 200)
                self.assertEqual(vdata["status"], "invalid_qwn")
                self.assertFalse(vdata["supported_by_qwnrun"])

                # 3. Tampered model rejected by /v1/qwanto/load (HTTP 400)
                with self.assertRaises(urllib.error.HTTPError) as ctx400:
                    _post_json(f"{base}/v1/qwanto/load", {"model_path": str(tampered_copy)})
                self.assertEqual(ctx400.exception.code, 400)

                # 4. SSE stream preserves security headers
                req = urllib.request.Request(
                    f"{base}/v1/chat/completions",
                    data=json.dumps({
                        "model": "valid.qwn",
                        "messages": [{"role": "user", "content": "Hi"}],
                        "max_tokens": 4, "temperature": 0, "stream": True,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
                    self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")
                    self.assertTrue(resp.headers.get("Referrer-Policy"))
                    resp.read()

                # 5. Static UI route (GET /) preserves security defense headers
                with urllib.request.urlopen(f"{base}/", timeout=15) as root_resp:
                    self.assertEqual(root_resp.status, 200)
                    self.assertEqual(root_resp.headers.get("X-Content-Type-Options"), "nosniff")
                    self.assertEqual(root_resp.headers.get("X-Frame-Options"), "DENY")
                    self.assertTrue(root_resp.headers.get("Referrer-Policy"))
                    root_resp.read()
            finally:
                try:
                    _post_json(f"{base}/v1/qwanto/unload", {})
                except Exception:
                    pass
                srv.terminate()
                srv.wait(timeout=10)
                shutil.rmtree(outside_dir, ignore_errors=True)

    def test_qwnrun_ignores_cwd_poisoned_cuda_dll(self):
        if not QWNRUN.is_file() or os.name != "nt":
            self.skipTest("Windows qwnrun binary check")
        smol = ROOT / "experiments" / "results" / "smollm2_135m_q8_0.qwn"
        if not smol.is_file():
            self.skipTest("smollm2_135m_q8_0.qwn unavailable")
        with tempfile.TemporaryDirectory() as td:
            # Put a corrupt fake qwn_cuda.dll inside CWD (NOT next to qwnrun.exe)
            (Path(td) / "qwn_cuda.dll").write_bytes(b"MZ_NOT_A_VALID_DLL" * 64)
            r = subprocess.run(
                [str(QWNRUN), str(smol), "Hello", "2", "128", "--backend", "cuda", "--thinking", "none"],
                cwd=td, capture_output=True, text=True, timeout=60,
            )
            # Must succeed loading the legitimate qwn_cuda.dll next to qwnrun.exe, ignoring CWD decoy
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("qwn_cuda.dll ABI 1 loaded", r.stderr)

    def test_blocked_hypervsq2_rejected_and_bypasses_blocked(self):
        hyper = ROOT / "experiments" / "results" / "4B_hyper_vsq2.qwn"
        if not hyper.is_file() or not QWNRUN.is_file():
            self.skipTest("4B_hyper_vsq2.qwn or qwnrun unavailable")

        # 1. Python integrity check MUST reject 4B_hyper_vsq2.qwn even with forged expected_sha256
        actual_sha = sha256_file(hyper)
        with self.assertRaises(AcquisitionError):
            verify_qwn_integrity(hyper, expected_sha256=actual_sha, record_on_first_pass=False)

        # 2. QWANTO_VERIFY_SHA256=0 MUST fail closed in Python even on valid artifacts
        smol = ROOT / "experiments" / "results" / "smollm2_135m_q8_0.qwn"
        if smol.is_file():
            old_flag = os.environ.get("QWANTO_VERIFY_SHA256")
            try:
                os.environ["QWANTO_VERIFY_SHA256"] = "0"
                with self.assertRaises(AcquisitionError):
                    verify_qwn_integrity(smol, record_on_first_pass=False)
            finally:
                if old_flag is None:
                    os.environ.pop("QWANTO_VERIFY_SHA256", None)
                else:
                    os.environ["QWANTO_VERIFY_SHA256"] = old_flag

        # 3. Direct native CLI MUST fail closed on blocked 4B_hyper_vsq2.qwn and on bypass flags
        r_blk = subprocess.run(
            [str(QWNRUN), str(hyper), "Hi", "2", "128", "--backend", "cpu", "--thinking", "none"],
            capture_output=True, text=True, timeout=60,
        )
        self.assertNotEqual(r_blk.returncode, 0)
        self.assertIn("BLOCKED", r_blk.stderr)

        for flag in ("--no-verify", "--skip-sha256", "--bypass-sha256"):
            r_flg = subprocess.run(
                [str(QWNRUN), str(smol if smol.is_file() else hyper), "Hi", "2", "128", flag],
                capture_output=True, text=True, timeout=60,
            )
            self.assertNotEqual(r_flg.returncode, 0)

        # 4. Gateway /v1/agentic/task and /v1/autopilot/generate must fail closed when no verified model is active
        port = _free_port()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            d = Path(td)
            env = dict(os.environ)
            env["QWANTO_DISABLE_SETTINGS"] = "1"
            env["QWANTO_MODEL_ROOT"] = str(d)
            srv = subprocess.Popen(
                [sys.executable, str(C_DIR / "openai_server.py"),
                 "--backend", "none", "--host", "127.0.0.1", "--port", str(port)],
                cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            base = f"http://127.0.0.1:{port}"
            try:
                deadline = time.time() + 20
                while time.time() < deadline:
                    try:
                        with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                            if r.status == 200:
                                break
                    except Exception:
                        time.sleep(0.2)
                for route, payload in (
                    ("/v1/agentic/task", {"task": "hello"}),
                    ("/v1/autopilot/generate", {"prompt": "hello", "max_tokens": 2}),
                ):
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        _post_json(f"{base}{route}", payload)
                    self.assertEqual(ctx.exception.code, 503)

                # Truncated .qwn container rejected
                trunc = d / "truncated.qwn"
                if smol.is_file():
                    trunc.write_bytes(smol.read_bytes()[:8192])
                    with self.assertRaises(urllib.error.HTTPError) as ctx_t:
                        _post_json(f"{base}/v1/qwanto/load", {"model_path": str(trunc)})
                    self.assertEqual(ctx_t.exception.code, 400)
            finally:
                srv.terminate()
                srv.wait(timeout=10)

    def test_cli_unmanifested_fails_closed_and_explicit_register_workflow(self):
        smol = ROOT / "experiments" / "results" / "smollm2_135m_q8_0.qwn"
        if not smol.is_file() or not QWNRUN.is_file():
            self.skipTest("smollm2_135m_q8_0.qwn or qwnrun unavailable")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            d = Path(td)
            ext = d / "external_model.qwn"
            shutil.copy2(smol, ext)
            real_sha = sha256_file(ext)
            reg_file = d / "verified-models.json"
            base_env = dict(os.environ)
            base_env["QWANTO_DISABLE_SETTINGS"] = "1"
            base_env["QWANTO_VERIFIED_MODELS_FILE"] = str(reg_file)

            # 1. External unmanifested model with no expected hash/registry must fail closed (never "Deferred")
            r_unpinned = subprocess.run(
                [str(QWNRUN), str(ext), "Hi", "2", "128", "--backend", "cpu", "--thinking", "none"],
                env=base_env, capture_output=True, text=True, timeout=60,
            )
            self.assertNotEqual(r_unpinned.returncode, 0)
            self.assertNotIn("Deferred", r_unpinned.stderr + r_unpinned.stdout)

            # 2. QWANTO_VERIFY_SHA256=1 alone without a trusted pin must also fail closed
            env_v1 = dict(base_env)
            env_v1["QWANTO_VERIFY_SHA256"] = "1"
            r_v1 = subprocess.run(
                [str(QWNRUN), str(ext), "Hi", "2", "128", "--backend", "cpu", "--thinking", "none"],
                env=env_v1, capture_output=True, text=True, timeout=60,
            )
            self.assertNotEqual(r_v1.returncode, 0)
            self.assertNotIn("Deferred", r_v1.stderr + r_v1.stdout)

            # 3. Python TOFU self-hash mode (record_on_first_pass=True) must raise AcquisitionError
            with self.assertRaises(AcquisitionError):
                verify_qwn_integrity(ext, record_on_first_pass=True)
            with self.assertRaises(AcquisitionError):
                verify_qwn_integrity(ext, record_on_first_pass=False)

            # 4. Wrong --expected-sha256 rejected; exact --expected-sha256 succeeds
            r_bad_cli = subprocess.run(
                [str(QWNRUN), str(ext), "Hi", "2", "128", "--backend", "cpu", "--thinking", "none", "--expected-sha256", "0" * 64],
                env=base_env, capture_output=True, text=True, timeout=60,
            )
            self.assertNotEqual(r_bad_cli.returncode, 0)

            r_ok_cli = subprocess.run(
                [str(QWNRUN), str(ext), "Hi", "2", "128", "--backend", "cpu", "--thinking", "none", "--expected-sha256", real_sha],
                env=base_env, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(r_ok_cli.returncode, 0, r_ok_cli.stderr)

            # 5. --register-model without expected hash fails closed; with --expected-sha256 registers atomically
            r_reg_fail = subprocess.run(
                [str(QWNRUN), "--register-model", str(ext)],
                env=base_env, capture_output=True, text=True, timeout=60,
            )
            self.assertNotEqual(r_reg_fail.returncode, 0)

            r_reg_ok = subprocess.run(
                [str(QWNRUN), "--register-model", str(ext), "--expected-sha256", real_sha],
                env=base_env, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(r_reg_ok.returncode, 0, r_reg_ok.stderr)
            self.assertTrue(reg_file.is_file())

            # Registered model now runs without repeating --expected-sha256
            r_after_reg = subprocess.run(
                [str(QWNRUN), str(ext), "Hi", "2", "128", "--backend", "cpu", "--thinking", "none"],
                env=base_env, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(r_after_reg.returncode, 0, r_after_reg.stderr)

            # Tampering after registration must still fail closed
            _flip_payload_byte(ext)
            r_tamper = subprocess.run(
                [str(QWNRUN), str(ext), "Hi", "2", "128", "--backend", "cpu", "--thinking", "none"],
                env=base_env, capture_output=True, text=True, timeout=60,
            )
            self.assertNotEqual(r_tamper.returncode, 0)


if __name__ == "__main__":
    unittest.main()
