#!/usr/bin/env python3
"""Dependency-free OpenAI-compatible HTTP gateway for the qwanto engine."""

import argparse
import codecs
import collections
import contextlib
import hashlib
import json
import math
import mimetypes
import os
import select
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit
import urllib.request
import dataclasses
from typing import List, Dict, Any, Iterator, Union
import backends
import orchestrator
import io
import zipfile
from model_acquisition import (
    AcquisitionError,
    DirectHttpsProvider,
    HuggingFaceProvider,
    LocalFileProvider,
    SafeDownloadManager,
    convert_to_qwn,
    native_smoke_test,
    model_preset_catalog,
    model_preset_manifests,
    provider_catalog,
    register_verified_qwn,
    sha256_file,
    validate_qwn,
    verify_qwn_integrity,
)


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.resolve()
GATEWAY_API_VERSION = "1"
GATEWAY_VERSION = "0.1.0-beta.4"
_QWN_DISCOVERY_CACHE = {}
_EVIDENCE_HASH_CACHE = {}
GITHUB_ISSUES_URL = "https://api.github.com/repos/SaifHu98/Qwanto/issues"
DEFAULT_HARDWARE_FIT_CONTEXT = 4096
QWN_MINIMUM_WORKING_SET_BYTES = 1024 * 1024 * 1024


def _default_runtime_threads():
    """Return an explicit QWANTO_THREADS override, or None to let qwnrun
    auto-tune to one thread per physical core (measured faster than both a
    fixed 8-thread cap and full logical-thread oversubscription)."""
    raw = os.environ.get("QWANTO_THREADS", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if 1 <= value <= 256 else None


def _default_model_root():
    """Return the per-user managed library; never use the install directory."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")
        return Path(base) / "Qwanto" / "models"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Qwanto" / "models"
    base = os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")
    return Path(base) / "qwanto" / "models"


MODEL_ROOT = Path(os.environ.get("QWANTO_MODEL_ROOT", _default_model_root())).expanduser().resolve()
MODEL_PATHS_FILE = Path(os.environ.get("QWANTO_MODEL_PATHS_FILE", MODEL_ROOT.parent / "model-paths.json")).expanduser().resolve()


def _hidden_process_kwargs():
    """Prevent internal Windows runtime children from opening a console window."""
    if os.name != "nt":
        return {}
    return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}


def _qwnrun_path():
    configured = os.environ.get("QWANTO_QWNRUN")
    candidates = (
        Path(configured) if configured else None,
        HERE / "qwnrun.exe",
        HERE / "qwnrun",
        PROJECT_ROOT / "c" / "qwnrun.exe",
        PROJECT_ROOT / "c" / "qwnrun",
    )
    return next((candidate for candidate in candidates if candidate and candidate.is_file()), None)


def _qwn_quantization(info):
    dtype = (info.get("tensors") or [{}])[0].get("dtype")
    return {
        0: "FP32",
        1: "FP16",
        2: "Q4_0",
        3: "HyperVSQ-2",
        4: "TWLA 1.58-bit",
        5: "TurboQuant",
        6: "Q8_0",
    }.get(dtype, "Unknown")


def _measured_evidence():
    for path in (PROJECT_ROOT / "benchmark_evidence.json", HERE / "benchmark_evidence.json"):
        if not path.is_file():
            continue
        try:
            evidence = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if evidence.get("evidence_classification") == "MEASURED":
            return evidence, path
    return None, None


def create_github_issue(title, body, category):
    """Create one explicitly-consented issue without retaining credentials or diagnostics."""
    token = os.environ.get("QWANTO_GITHUB_TOKEN", "").strip()
    if not token:
        raise APIError(503, "GitHub issue creation is unavailable. Set QWANTO_GITHUB_TOKEN in the desktop environment.",
                       code="github_token_unavailable")
    if not isinstance(title, str) or not title.strip() or len(title.strip()) > 160:
        raise APIError(400, "Issue title must contain 1 to 160 characters.", "title")
    if not isinstance(body, str) or not body.strip() or len(body.strip()) > 12000:
        raise APIError(400, "Issue description must contain 1 to 12000 characters.", "body")
    if category not in {"Bug", "Feature request", "Performance", "Privacy"}:
        raise APIError(400, "Unsupported issue category.", "category")
    payload = json.dumps({
        "title": f"[{category}] {title.strip()}",
        "body": body.strip(),
        "labels": ["qwanto-code-feedback"],
    }).encode("utf-8")
    request = urllib.request.Request(
        GITHUB_ISSUES_URL,
        data=payload,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": f"Qwanto-Code/{GATEWAY_VERSION}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            created = json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code in {401, 403}:
            raise APIError(403, "GitHub rejected the configured token or repository permission.",
                           code="github_forbidden")
        raise APIError(502, f"GitHub issue creation failed with HTTP {exc.code}.", code="github_upstream_error")
    except (OSError, ValueError, json.JSONDecodeError):
        raise APIError(502, "GitHub issue creation could not reach the GitHub API.", code="github_unavailable")
    url = created.get("html_url") if isinstance(created, dict) else None
    number = created.get("number") if isinstance(created, dict) else None
    if not isinstance(url, str) or not url.startswith("https://github.com/SaifHu98/Qwanto/issues/"):
        raise APIError(502, "GitHub returned an invalid issue location.", code="github_invalid_response")
    return {"status": "created", "url": url, "number": number}


_INTELLIGENCE_MEMORY = None
_SKILL_REGISTRY = None
_FEEDBACK_MGR = None
_INTELLIGENCE_EVAL = None


def _get_intelligence_subsystem():
    global _INTELLIGENCE_MEMORY, _SKILL_REGISTRY, _FEEDBACK_MGR, _INTELLIGENCE_EVAL
    if _INTELLIGENCE_MEMORY is None:
        try:
            from intelligence.memory import IntelligenceMemory
            from intelligence.skills import SkillRegistry
            from intelligence.feedback import FeedbackManager
            from intelligence.evaluator import IntelligenceEvaluator
            _INTELLIGENCE_MEMORY = IntelligenceMemory()
            _SKILL_REGISTRY = SkillRegistry()
            _FEEDBACK_MGR = FeedbackManager(memory=_INTELLIGENCE_MEMORY)
            _INTELLIGENCE_EVAL = IntelligenceEvaluator()
        except Exception as exc:
            print(f"[warn] Intelligence subsystem init failed: {exc}", file=sys.stderr)
    return _INTELLIGENCE_MEMORY, _SKILL_REGISTRY, _FEEDBACK_MGR, _INTELLIGENCE_EVAL


def _qwn_hardware_fit(size_bytes, info=None, context_size=None):
    try:
        from resource_plan import memory_available
        import shutil
        available_ram = int(memory_available())
        available_disk = int(shutil.disk_usage(PROJECT_ROOT).free)
    except Exception as exc:
        return {"status": "unavailable", "reason": f"Hardware inspection unavailable: {exc}"}
    arch_dims = tuple(info.get("arch_dims") or ()) if isinstance(info, dict) else ()
    estimated_kv = 0
    model_context = 0
    evaluated_context = DEFAULT_HARDWARE_FIT_CONTEXT
    if len(arch_dims) >= 8:
        _, _, layers, _, head_dim, kv_heads, _, model_context = (int(value) for value in arch_dims[:8])
        requested_context = int(context_size or DEFAULT_HARDWARE_FIT_CONTEXT)
        if model_context > 0 and requested_context > model_context:
            return {
                "status": "failed",
                "reason": f"Requested context {requested_context} exceeds the model limit {model_context}.",
                "available_ram_bytes": available_ram,
                "available_disk_bytes": available_disk,
                "model_context_size": model_context,
                "evaluated_context_size": requested_context,
            }
        evaluated_context = min(requested_context, model_context) if model_context > 0 else requested_context
        if layers > 0 and head_dim > 0 and kv_heads > 0 and evaluated_context > 0:
            estimated_kv = layers * evaluated_context * kv_heads * head_dim * 2 * 2
    mapped_working_set = min(int(size_bytes), QWN_MINIMUM_WORKING_SET_BYTES)
    required_ram = mapped_working_set + estimated_kv
    if required_ram > available_ram:
        return {
            "status": "failed",
            "reason": "The selected context's FP16 KV cache plus the minimum mapped working set exceeds available RAM.",
            "available_ram_bytes": available_ram,
            "available_disk_bytes": available_disk,
            "model_context_size": model_context,
            "evaluated_context_size": evaluated_context,
            "mapped_model_bytes": int(size_bytes),
            "estimated_working_set_bytes": mapped_working_set,
            "estimated_kv_cache_bytes": estimated_kv,
            "required_ram_bytes": required_ram,
        }
    return {
        "status": "fit",
        "reason": "The selected context's FP16 KV cache and minimum working set fit available RAM; model weights remain file-mapped through the QWN RAM/NVMe tiers.",
        "available_ram_bytes": available_ram,
        "available_disk_bytes": available_disk,
        "model_context_size": model_context,
        "evaluated_context_size": evaluated_context,
        "mapped_model_bytes": int(size_bytes),
        "estimated_working_set_bytes": mapped_working_set,
        "estimated_kv_cache_bytes": estimated_kv,
        "required_ram_bytes": required_ram,
    }


def _model_file_metadata(path):
    try:
        size_bytes = path.stat().st_size
    except OSError:
        size_bytes = 0
    return {
        "size_bytes": size_bytes,
        "size_formatted": f"{size_bytes / (1024 ** 3):.2f} GB",
        "disk_location": str(path),
    }


def _describe_model_bundle(path):
    marker = path / ".qwanto-bundle.json"
    if not marker.is_file():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        files = data.get("files") if isinstance(data.get("files"), list) else []
        completed = data.get("completed_files") if isinstance(data.get("completed_files"), list) else []
        total_bytes = sum(
            (path / str(item.get("filename", ""))).stat().st_size
            for item in files
            if isinstance(item, dict) and (path / str(item.get("filename", ""))).is_file()
        )
        return {
            "bundle_id": data.get("preset_id", path.name),
            "bundle_files": len(files),
            "bundle_completed_files": len(completed),
            "bundle_entrypoint": str(path / str(files[0].get("filename", ""))) if files and isinstance(files[0], dict) else "",
            "runtime_state": data.get("runtime_state", "external_source_only"),
            "compatibility_state": "external_source_only",
            "qwn_validation": {"status": "not_applicable", "reason": "Official GGUF source bundle; native QWN activation is not available for this artifact."},
            "supported_by_qwnrun": False,
            "format": "GGUF source bundle",
            "size_bytes": total_bytes,
            "size_formatted": f"{total_bytes / (1024 ** 3):.2f} GB",
            "disk_location": str(path),
            "source_metadata": data.get("metadata", {}),
        }
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return {
            "compatibility_state": "invalid",
            "qwn_validation": {"status": "failed", "reason": "Invalid Qwanto model bundle manifest."},
            "supported_by_qwnrun": False,
            "format": "Invalid model bundle",
        }


def _describe_qwn(path):
    stat = path.stat()
    cache_key = (str(path), stat.st_size, stat.st_mtime_ns)
    cached = _QWN_DISCOVERY_CACHE.get(cache_key)
    if cached:
        return dict(cached)
    try:
        validation = validate_qwn(path, include_hash=False)
        info = validation["info"]
        descriptor = {
            "qwn_validation": {"status": "passed", "reason": "QWN header, tail index, descriptor bounds, and alignment validated."},
            "compatibility_state": "compatible",
            "quantization": _qwn_quantization(info),
            "n_tensors": info.get("n_tensors"),
            "arch_dims": info.get("arch_dims"),
            "supported_by_qwnrun": bool(_qwnrun_path()),
            "hardware_fit": _qwn_hardware_fit(stat.st_size, info),
            "format": ".qwn container",
        }
        descriptor.update(_model_file_metadata(path))
    except Exception as exc:
        descriptor = {
            "qwn_validation": {"status": "failed", "reason": str(exc)},
            "compatibility_state": "invalid",
            "quantization": "Unknown",
            "n_tensors": None,
            "arch_dims": None,
            "supported_by_qwnrun": False,
            "hardware_fit": {"status": "not_evaluated", "reason": "QWN validation failed."},
            "format": ".qwn container",
        }
        descriptor.update(_model_file_metadata(path))
    _QWN_DISCOVERY_CACHE[cache_key] = descriptor
    return dict(descriptor)


def _model_recommendation(models):
    evidence, evidence_path = _measured_evidence()
    model_meta = (evidence or {}).get("model_metadata") or {}
    evidence_path_value = model_meta.get("path")
    evidence_sha = model_meta.get("sha256")
    measured = (evidence or {}).get("measured_evidence") or {}
    candidates = []
    native_qwn = []
    for model in models:
        if model.get("type") != "qwn" or model.get("compatibility_state") != "compatible":
            continue
        if not model.get("supported_by_qwnrun") or model.get("hardware_fit", {}).get("status") != "fit":
            continue
        native_qwn.append(model)
        model_path = Path(model["path"]).resolve()
        if evidence_path_value and Path(evidence_path_value).resolve() == model_path:
            key = (str(model_path), model_path.stat().st_size, model_path.stat().st_mtime_ns)
            actual_sha = _EVIDENCE_HASH_CACHE.get(key)
            if actual_sha is None:
                actual_sha = sha256_file(model_path)
                _EVIDENCE_HASH_CACHE[key] = actual_sha
            if evidence_sha and actual_sha == evidence_sha:
                candidates.append((float(measured.get("tok_per_sec") or 0), model, "measured evidence"))

    qwen_targets = [
        model for model in native_qwn
        if "qwen3.8-27b" in model.get("name", "").lower() and "hyper" in model.get("name", "").lower()
    ]
    if qwen_targets:
        selected = qwen_targets[0]
        reason = "Exact Qwen3.8-27B hyper QWN is present, structurally validated, qwnrun-supported, and hardware-fit; no unmeasured speed is claimed."
        selected["recommended"] = True
        selected["recommendation_reason"] = reason
        return {
            "model": selected,
            "reason": reason,
            "evidence_source": None,
            "measured_throughput_tok_s": None,
            "measured_ttft_ms": None,
            "selection_basis": "validated Qwen target",
        }

    if candidates:
        _, selected, source = max(candidates, key=lambda item: item[0])
        selected["recommended"] = True
        selected["recommendation_reason"] = "Available, validated, qwnrun-supported, hardware-fit local QWN with matching measured native evidence."
        return {
            "model": selected,
            "reason": "Available, validated, qwnrun-supported, hardware-fit local QWN with matching measured native evidence.",
            "evidence_source": str(evidence_path),
            "measured_throughput_tok_s": measured.get("tok_per_sec"),
            "measured_ttft_ms": measured.get("ttft_ms") if measured.get("ttft_ms") not in (0, 0.0) else None,
            "selection_basis": source,
        }
    return {
        "model": None,
        "reason": "No local QWN model has matching measured native evidence, qwnrun support, and a passing hardware-fit check.",
        "evidence_source": str(evidence_path) if evidence_path else None,
        "measured_throughput_tok_s": None,
        "measured_ttft_ms": None,
        "selection_basis": "none",
    }


def _is_safe_path(target_path: Union[str, Path], allowed_dirs: List[Path] = None) -> bool:
    """Audit and validate that target_path resides safely within project or allowed directories."""
    try:
        resolved = Path(target_path).resolve()
        if allowed_dirs:
            return any(resolved == d.resolve() or d.resolve() in resolved.parents for d in allowed_dirs)
        # Default safety boundary: project root or the explicitly configured
        # user-managed model library used by the packaged desktop sidecar.
        return any(resolved == root or root in resolved.parents for root in (PROJECT_ROOT, MODEL_ROOT))
    except Exception:
        return False


def _configured_model_dirs() -> list[Path]:
    """Return only explicitly managed model directories for source conversion."""
    roots = [MODEL_ROOT]
    raw_paths = os.environ.get("QWANTO_MODEL_PATHS", "")
    roots.extend(Path(value).expanduser() for value in raw_paths.split(";") if value.strip())
    if MODEL_PATHS_FILE.is_file():
        try:
            configured = json.loads(MODEL_PATHS_FILE.read_text(encoding="utf-8"))
            roots.extend(Path(value).expanduser() for value in configured if isinstance(value, str))
        except (OSError, TypeError, json.JSONDecodeError):
            pass
    return [root.resolve() for root in roots if root.exists() and root.is_dir()]


def _is_managed_model_source(path: Path) -> bool:
    return _is_safe_path(path.resolve(), allowed_dirs=_configured_model_dirs())


def _qwn_executable(engine):
    """Resolve the qwnrun executable for a configured engine path.

    The engine path may point at an unrelated launcher (``c/coli serve`` passes
    the legacy ``glm`` engine), so only a file that actually is qwnrun may be
    returned as-is; anything else resolves to the sibling build output.
    """
    configured = Path(engine)
    suffix = ".exe" if sys.platform == "win32" else ""
    if configured.is_file() and configured.stem.lower().startswith("qwnrun"):
        return configured
    candidate = Path(engine).with_name("qwnrun" + suffix)
    if candidate.is_file():
        return candidate
    return PROJECT_ROOT / "c" / ("qwnrun" + suffix)


PINNED_LLAMA_CPP_TAG = os.environ.get("QWANTO_LLAMA_CPP_TAG", "b13032")


def _download_verified_zip_asset(asset: dict, target_dir: Path) -> list[Path]:
    """Download a GitHub release zip asset, verify optional SHA-256 digest, and extract safely."""
    zip_url = asset.get("browser_download_url")
    if not zip_url or not str(zip_url).startswith("https://"):
        raise RuntimeError(f"Invalid asset download URL: {zip_url!r}")
    fname = os.path.basename(zip_url)
    print(f"[external-runtime] Downloading {fname}...", file=sys.stderr)
    zip_req = urllib.request.Request(zip_url, headers={"User-Agent": "qwanto/1.0"})
    zip_resp = urllib.request.urlopen(zip_req, timeout=300)
    raw = zip_resp.read()
    digest = str(asset.get("digest") or "")
    if digest.startswith("sha256:"):
        expected = digest.split(":", 1)[1].strip().lower()
        actual = hashlib.sha256(raw).hexdigest().lower()
        if actual != expected:
            raise RuntimeError(f"SHA-256 mismatch on {fname}: expected {expected}, got {actual}")
        print(f"[external-runtime] Verified SHA-256 for {fname}: {actual[:16]}...", file=sys.stderr)

    extracted: list[Path] = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for name in zf.namelist():
            stem = os.path.basename(name)
            if not stem or stem in (".", "..") or "/" in stem or "\\" in stem:
                continue
            target = (target_dir / stem).resolve()
            if target.parent != target_dir.resolve():
                raise RuntimeError(f"Blocked unsafe zip member path: {name!r}")
            with zf.open(name) as src, open(target, "wb") as dst:
                dst.write(src.read())
            extracted.append(target)
    return extracted


def _ensure_llama_server(allow_download: bool = False) -> str | None:
    """Locate an installed llama-server executable (preferring repo-local c/llama-server)."""
    import shutil
    # 1. Check project directory first (SHA-256 verified CUDA runtime if staged)
    local_exe = HERE / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
    if local_exe.exists():
        return str(local_exe)
    # 2. Check PATH
    exe = shutil.which("llama-server")
    if exe:
        return exe

    # 3. If external downloads are disabled (default local-only profile), fail safely
    if not allow_download and not os.environ.get("QWANTO_ALLOW_EXTERNAL_RUNTIME") == "1":
        print(
            "[local-only] Automatic download of external runtimes is disabled in default local-only profile. "
            "Use native .qwn models with qwnrun or supply local llama-server on PATH (or opt-in via --allow-external-runtime).",
            file=sys.stderr
        )
        return None

    # 4. Detect GPU vendor for optimal backend selection if explicitly allowed
    gpu_vendor = "unknown"
    try:
        result = subprocess.run(["wmic", "path", "win32_videocontroller", "get", "name"], capture_output=True, text=True, timeout=5, **_hidden_process_kwargs())
        gpu_name = result.stdout.lower()
        if "nvidia" in gpu_name or "geforce" in gpu_name or "rtx" in gpu_name or "gtx" in gpu_name:
            gpu_vendor = "nvidia"
        elif "amd" in gpu_name or "radeon" in gpu_name:
            gpu_vendor = "amd"
        elif "intel" in gpu_name:
            gpu_vendor = "intel"
    except Exception:
        pass
    print(f"[external-runtime] Detected GPU vendor: {gpu_vendor}", file=sys.stderr)
    # 5. Download pinned ggml-org/llama.cpp release only when explicitly authorized
    tag = PINNED_LLAMA_CPP_TAG
    print(f"[external-runtime] Opt-in download authorized: fetching pinned llama.cpp {tag}...", file=sys.stderr)
    try:
        req = urllib.request.Request(
            f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{tag}",
            headers={"Accept": "application/json", "User-Agent": "qwanto/1.0"}
        )
        resp = urllib.request.urlopen(req, timeout=15)
        release = json.loads(resp.read().decode("utf-8"))
        assets = release.get("assets", [])

        def asset_score(name):
            n = name.lower()
            if not (n.startswith("llama-") and "win" in n and n.endswith(".zip")):
                return -1
            score = 0
            if gpu_vendor == "nvidia":
                if "cuda-12.4" in n: score = 12
                elif "cuda" in n: score = 10
                elif "vulkan" in n: score = 5
            else:
                if "vulkan" in n: score = 10
                elif "cuda" in n: score = 4
            if "hip" in n: score = max(score, 2)
            if "opencl" in n: score = max(score, 1)
            if "arm64" in n: score = 0
            return score

        chosen = None
        best_score = -1
        for a in assets:
            s = asset_score(a.get("name", ""))
            if s > best_score:
                best_score = s
                chosen = a
        if not chosen:
            print(f"[external-runtime] Could not find Windows release asset in {tag}", file=sys.stderr)
            return None

        extracted = _download_verified_zip_asset(chosen, HERE)
        if "cuda-12.4" in chosen.get("name", "").lower():
            for a in assets:
                if a.get("name", "").lower().startswith("cudart-llama-bin-win-cuda-12.4") and a.get("name", "").lower().endswith(".zip"):
                    extracted.extend(_download_verified_zip_asset(a, HERE))
                    break

        if local_exe.exists():
            print(f"[external-runtime] Downloaded pinned llama-server {tag} to {HERE}", file=sys.stderr)
            return str(local_exe)
        for p in extracted:
            try:
                p.unlink()
            except OSError:
                pass
        print("[external-runtime] llama-server.exe not found in downloaded archive", file=sys.stderr)
        return None
    except Exception as e:
        print(f"[external-runtime] Failed to download llama-server: {e}", file=sys.stderr)
        return None


_LLAMA_HELP_CACHE: collections.OrderedDict = collections.OrderedDict()
_MAX_HELP_CACHE_SIZE = 32

ALLOWED_KV_QUANTS = ("f16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0")


def _llama_help(exe) -> str:
    """`llama-server --help` output, cached — used to adapt flags to the
    installed llama.cpp version (e.g. -fa boolean vs -fa on|off|auto)."""
    exe = str(exe)
    if exe in _LLAMA_HELP_CACHE:
        _LLAMA_HELP_CACHE.move_to_end(exe)
        return _LLAMA_HELP_CACHE[exe]
    try:
        out = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=15, **_hidden_process_kwargs())
        text = (out.stdout or "") + (out.stderr or "")
    except Exception:
        text = ""
    if len(_LLAMA_HELP_CACHE) >= _MAX_HELP_CACHE_SIZE:
        _LLAMA_HELP_CACHE.popitem(last=False)
    _LLAMA_HELP_CACHE[exe] = text
    return text


def _build_llama_cmd(exe, model_path, ctx_size, threads, server=None, port=8080):
    """Build the llama-server command line: orchestrator plan (GPU/RAM/CPU/
    NVMe split) + acceleration flags (-fa, KV quant, speculative decoding),
    each adapted to the flags the installed llama-server actually supports."""
    fa = bool(getattr(server, "flash_attention", True))
    kvq = str(getattr(server, "kv_cache_quant", "q4_0"))
    spec = bool(getattr(server, "speculative_decoding", False))
    draft = str(getattr(server, "draft_model_path", "") or "")
    resources = getattr(server, "resources", None) or {"cpu": 100}

    plan = None
    try:
        plan = orchestrator.plan(model_path, ctx_size=int(ctx_size),
                                 kv_cache_quant=kvq if fa else "f16",
                                 cpu_limit=int(resources.get("cpu", 100)))
        print("[orchestrator]\n  " + orchestrator.describe(plan).replace("\n", "\n  "),
              file=sys.stderr)
    except Exception as e:
        print(f"[orchestrator] planning failed ({e}); using defaults", file=sys.stderr)

    ngl, batch, ubatch, tensor_split = 999, 512, 512, None
    n_cpu_moe = None
    lazy_mode = None
    override_tensors = []
    if plan:
        ngl, batch, ubatch = plan["ngl"], plan["batch"], plan["ubatch"]
        tensor_split = plan.get("tensor_split")
        threads = plan["threads"]
        n_cpu_moe = plan.get("n_cpu_moe")
        lazy_mode = plan.get("lazy_mode")
        override_tensors = plan.get("override_tensors") or []

    parallel = max(1, int(getattr(server, "kv_slots", 1) or 1))
    help_text = _llama_help(exe)
    cmd = [str(exe), "-m", str(model_path),
           "--port", str(port), "--host", "127.0.0.1",
           "--ctx-size", str(ctx_size), "--parallel", str(parallel),
           "-ngl", str(ngl), "-t", str(threads),
           "-b", str(batch), "-ub", str(ubatch)]

    if "--load-mode" in help_text:
        cmd += ["--load-mode", "mmap"]
    elif "--mmap" in help_text:
        cmd += ["--mmap"]
    if lazy_mode and "--lazy-mode" in help_text:
        cmd += ["--lazy-mode", str(lazy_mode)]
    if n_cpu_moe is not None and int(n_cpu_moe) > 0 and "--n-cpu-moe" in help_text:
        cmd += ["--n-cpu-moe", str(int(n_cpu_moe))]
    if override_tensors and "--override-tensor" in help_text:
        for pat, dev in override_tensors:
            cmd += ["-ot", f"{pat}={dev}"]

    if tensor_split and "--tensor-split" in help_text:
        cmd += ["-ts", tensor_split]

    # Flash Attention: recent llama.cpp takes on|off|auto, older is boolean
    if "--flash-attn" in help_text:
        import re as _re
        takes_value = bool(_re.search(r"flash-attn[^\n]*\bauto\b", help_text))
        if fa:
            cmd += ["-fa", "on"] if takes_value else ["-fa"]
        elif takes_value:
            cmd += ["-fa", "off"]

    # KV cache quantization (V-cache quant requires flash attention)
    if plan and int(plan.get("ple_table_bytes") or 0) > 0 and kvq == "q4_0":
        kvq = "q8_0"
    if kvq in ALLOWED_KV_QUANTS and kvq != "f16" and "--cache-type-k" in help_text:
        cmd += ["-ctk", kvq]
        if fa and "--cache-type-v" in help_text:
            cmd += ["-ctv", kvq]

    # Speculative decoding: external draft OR draftless self-speculative ngram-mod
    if spec and draft and os.path.exists(draft) and "--model-draft" in help_text:
        cmd += ["-md", draft]
        if "--draft-max" in help_text:
            cmd += ["--draft-max", "16", "--draft-min", "4"]
        elif "--draft " in help_text:
            cmd += ["--draft", "16"]
        if "--gpu-layers-draft" in help_text:
            cmd += ["-ngld", "999"]
        print(f"[accel] speculative decoding: draft={draft}", file=sys.stderr)
    elif spec and "--spec-type" in help_text:
        cmd += ["--spec-type", "ngram-mod"]
        print("[accel] speculative decoding: ngram-mod", file=sys.stderr)

    return cmd


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _spawn_llama_server(exe: str, model_path: str, ctx_size: int, threads: int,
                        server=None, timeout_s: float = 120.0):
    port = _free_loopback_port()
    cmd = _build_llama_cmd(exe, model_path, ctx_size, threads, server=server, port=port)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **_hidden_process_kwargs(),
    )
    health_url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early (code={proc.returncode})")
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                if resp.status == 200:
                    return proc, f"http://127.0.0.1:{port}/v1/"
        except Exception:
            time.sleep(0.25)
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        pass
    raise RuntimeError(f"llama-server failed health check within {timeout_s:.0f}s")


END = b"\x01\x01END\x01\x01\n"
READY = b"\x01\x01READY\x01\x01\n"
MAX_BODY = 4 << 20
DEFAULT_CORS_ORIGINS = (
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://tauri.localhost",
    "tauri://localhost",
)


class APIError(Exception):
    def __init__(self, status, message, param=None, code=None, error_type="invalid_request_error",
                 headers=None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.param = param
        self.code = code
        self.error_type = error_type
        self.headers = headers or {}


class ClientCancelled(Exception):
    pass


def error_object(error):
    return {"error": {"message": error.message, "type": error.error_type,
                      "param": error.param, "code": error.code}}


class GenerationScheduler:
    """Bounded FIFO admission for the engine's independent KV contexts."""

    def __init__(self, max_queue=8, queue_timeout=300, capacity=1):
        if max_queue < 0:
            raise ValueError("max_queue cannot be negative")
        if queue_timeout <= 0:
            raise ValueError("queue_timeout must be positive")
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.max_queue = max_queue
        self.queue_timeout = queue_timeout
        self.capacity = capacity
        self.free_slots = set(range(capacity))
        self.condition = threading.Condition()
        self.queue = collections.deque()
        self.active = 0
        self.closed = False
        self.admitted = 0
        self.completed = 0
        self.rejected = 0
        self.timed_out = 0
        self.cancelled = 0

    @contextlib.contextmanager
    def admit(self, cancelled=None, slot=None):
        ticket = object()
        queued_at = time.monotonic()
        with self.condition:
            if self.closed:
                raise APIError(503, "The inference scheduler is shutting down.", None,
                               "scheduler_closed", "server_error")
            if (self.active >= self.capacity or self.queue) and len(self.queue) >= self.max_queue:
                self.rejected += 1
                raise APIError(429, "The inference queue is full.", None, "queue_full",
                               "rate_limit_error", {"Retry-After": "1"})
            self.queue.append(ticket)
            deadline = queued_at + self.queue_timeout
            while True:
                if self.closed:
                    self.queue.remove(ticket)
                    self.condition.notify_all()
                    raise APIError(503, "The inference scheduler is shutting down.", None,
                                   "scheduler_closed", "server_error")
                available = min(self.free_slots) if slot is None and self.free_slots else slot
                if self.queue[0] is ticket and available in self.free_slots:
                    break
                if cancelled and cancelled():
                    self.queue.remove(ticket)
                    self.cancelled += 1
                    self.condition.notify_all()
                    raise ClientCancelled()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.queue.remove(ticket)
                    self.timed_out += 1
                    self.condition.notify_all()
                    raise APIError(429, "Timed out waiting for the inference engine.", None,
                                   "queue_timeout", "rate_limit_error", {"Retry-After": "1"})
                self.condition.wait(min(remaining, 0.25))
            self.queue.popleft()
            self.free_slots.remove(available)
            self.active += 1
            self.admitted += 1
            wait_seconds = time.monotonic() - queued_at
        try:
            yield wait_seconds, available
        finally:
            with self.condition:
                self.active -= 1
                self.free_slots.add(available)
                self.completed += 1
                self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            return {"active": self.active, "queued": len(self.queue),
                    "capacity": self.capacity,
                    "max_queue": self.max_queue, "queue_timeout_seconds": self.queue_timeout,
                    "admitted": self.admitted, "completed": self.completed,
                    "rejected": self.rejected, "timed_out": self.timed_out,
                    "cancelled": self.cancelled}

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()


def content_text(content, param):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise APIError(400, "Message content must be a string or an array of text parts.", param)
    parts = []
    for index, part in enumerate(content):
        if not isinstance(part, dict) or part.get("type") not in ("text", "input_text"):
            raise APIError(400, "Colibri currently supports text message content only.",
                           f"{param}.{index}", "unsupported_content_type")
        if not isinstance(part.get("text"), str):
            raise APIError(400, "Text content parts require a string `text` field.",
                           f"{param}.{index}.text")
        parts.append(part["text"])
    return "".join(parts)


# ---- GLM-5.2 tool calling -----------------------------------------------------------------
# The model expresses tool calls as ordinary text (from chat_template.jinja):
#   <tool_call>{name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value>...</tool_call>
# and tool results come back as <|observation|><tool_response>{content}</tool_response>.
# We render those markers into the prompt and parse them back into OpenAI `tool_calls`.
import re

BOX_START, BOX_END = "<tool_call>", "</tool_call>"
TR_OPEN,  TR_CLOSE = "<tool_response>", "</tool_response>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"

_BOX_RE  = re.compile(re.escape(BOX_START) + r"(.*?)" + re.escape(BOX_END), re.DOTALL)
_ARG_RE  = re.compile(r"<arg_key>([^<]*)</arg_key><arg_value>(.*?)</arg_value>", re.DOTALL)
_NAME_RE = re.compile(r"\s*([A-Za-z0-9_.\-]+)")
_TAG_RE  = re.compile(r"</?arg_key>|</?arg_value>")

# De-mangler: opt-in recovery for heavily-quantized models that drop the
# <arg_key>K</arg_key><arg_value> structure. Default OFF (never rewrites well-formed output).
_SALVAGE = os.environ.get("QWANTO_TOOL_SALVAGE", "0") == "1"


def _tool_param_order(tools):
    """name -> ordered param names (required first) from the request schema, for de-mangling."""
    out = {}
    for tool in (tools or []):
        fn = tool.get("function", tool) if isinstance(tool, dict) else {}
        name = fn.get("name")
        if not name:
            continue
        params = ((fn.get("parameters") or {}).get("properties") or {})
        required = list((fn.get("parameters") or {}).get("required") or [])
        out[name] = required + [p for p in params if p not in required]
    return out


def _tool_param_types(tools):
    """name -> {param: declared JSON-schema type}. The model emits every argument as text;
    without the schema a string-typed value that happens to look numeric ("12345" for an
    order id, an SKU, a phone number) would be json.loads()'d into an int and the tool would
    receive the wrong type."""
    out = {}
    for tool in (tools or []):
        fn = tool.get("function", tool) if isinstance(tool, dict) else {}
        name = fn.get("name")
        if not name:
            continue
        props = ((fn.get("parameters") or {}).get("properties") or {})
        types = {}
        for key, spec in props.items():
            if isinstance(spec, dict):
                t = spec.get("type")
                if isinstance(t, list):          # {"type": ["string", "null"]}
                    t = next((x for x in t if x != "null"), None)
                types[key] = t
        out[name] = types
    return out


def _coerce_arg(value, declared):
    """Decode a raw <arg_value> according to the declared schema type.

    A string-typed parameter is kept verbatim -- never parsed as JSON. Everything else keeps
    the previous permissive behaviour (parse if it parses, otherwise leave as text)."""
    if declared == "string":
        return value
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return value
    if declared in ("integer", "number") and isinstance(parsed, bool):
        return value                              # `true` is not a number
    if declared and declared not in ("integer", "number", "boolean", "object", "array"):
        return value
    return parsed


_STOP_TEMPLATE_TOKENS = (
    "<|im_end|>",
    "<|im_start|>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<|eot_id|>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
    "<|developer|>",
    "<|observation|>",
    "<|start_of_role|>",
    "<|end_of_role|>",
)

_STRIP_TEMPLATE_TOKENS = (
    "</sop>",
    "<sop>",
    "[gMASK]",
    "<|student|>",
    "<tool_response>",
    "</tool_response>",
)

_CONTROL_MARKERS = _STOP_TEMPLATE_TOKENS + _STRIP_TEMPLATE_TOKENS + (THINK_OPEN, THINK_CLOSE)


def _pending_prefix_len(buf, markers):
    if not buf:
        return 0
    max_len = 0
    for m in markers:
        if len(m) > max_len:
            max_len = len(m)
    max_check = min(len(buf), max(0, max_len - 1))
    for length in range(max_check, 0, -1):
        tail = buf[-length:]
        for marker in markers:
            if len(marker) > length and marker.startswith(tail):
                return length
    return 0


def _find_earliest_marker(buf, markers):
    best_pos = -1
    best_marker = None
    for marker in markers:
        pos = buf.find(marker)
        if pos >= 0 and (best_pos < 0 or pos < best_pos):
            best_pos = pos
            best_marker = marker
    return best_pos, best_marker


def _strip_trailing_partial_template(buf):
    if not buf:
        return buf
    for length in range(min(len(buf), max(len(m) for m in _CONTROL_MARKERS)), 1, -1):
        tail = buf[-length:]
        for marker in _CONTROL_MARKERS:
            if len(marker) > length and marker.startswith(tail):
                return buf[:-length]
    return buf


def _sanitize_plain_text(text):
    clean = text or ""
    stop_pos, _ = _find_earliest_marker(clean, _STOP_TEMPLATE_TOKENS)
    if stop_pos >= 0:
        clean = clean[:stop_pos]
    for tok in _STRIP_TEMPLATE_TOKENS:
        clean = clean.replace(tok, "")
    clean = clean.replace(THINK_OPEN, "").replace(THINK_CLOSE, "")
    return _strip_trailing_partial_template(clean)


def parse_chat_output(reply, tools=None, initial_thinking=False):
    """Parse complete assistant text cleanly using the exact same state machine as streaming."""
    parser = StreamParser(_tool_param_types(tools), enable_tools=bool(tools),
                          initial_thinking=initial_thinking)
    deltas = parser.add_chunk(reply or "")
    deltas.extend(parser.finalize())
    content_parts = []
    reasoning_parts = []
    tool_calls_map = {}
    for d in deltas:
        if "content" in d and d["content"]:
            content_parts.append(d["content"])
        if "reasoning_content" in d and d["reasoning_content"]:
            reasoning_parts.append(d["reasoning_content"])
        for tc in d.get("tool_calls") or ():
            idx = tc["index"]
            entry = tool_calls_map.setdefault(idx, {
                "id": tc.get("id") or ("call_" + uuid.uuid4().hex[:24]),
                "type": "function",
                "function": {"name": "", "arguments": ""},
            })
            fn = tc.get("function") or {}
            if "name" in fn:
                entry["function"]["name"] = fn["name"]
            if "arguments" in fn:
                entry["function"]["arguments"] += fn["arguments"]
    calls = [tool_calls_map[i] for i in sorted(tool_calls_map)]
    return "".join(content_parts).strip(), "".join(reasoning_parts).strip(), calls


def parse_tool_calls(reply, tools=None):
    """Return (content, tool_calls). Strict parse with control-token sanitization;
    optional de-mangler (QWANTO_TOOL_SALVAGE=1) rescues malformed XML arguments."""
    param_order = _tool_param_order(tools)
    param_types = _tool_param_types(tools)
    clean_reply = reply or ""
    stop_pos, _ = _find_earliest_marker(clean_reply, _STOP_TEMPLATE_TOKENS)
    if stop_pos >= 0:
        clean_reply = clean_reply[:stop_pos]
    for tok in _STRIP_TEMPLATE_TOKENS:
        clean_reply = clean_reply.replace(tok, "")
    clean_reply = _strip_trailing_partial_template(clean_reply)

    calls, salvaged = [], []
    for match in _BOX_RE.finditer(clean_reply):
        inner = match.group(1)
        name_match = _NAME_RE.match(inner)
        name = name_match.group(1) if name_match else inner.strip()
        args = {}
        types = param_types.get(name, {})
        for arg in _ARG_RE.finditer(inner):
            key, value = arg.group(1), arg.group(2)
            args[key] = _coerce_arg(value, types.get(key))
        if not args and _SALVAGE:
            rest = inner[name_match.end():] if name_match else ""
            payload = _TAG_RE.sub("", rest).strip()
            if payload.startswith("(") and payload.endswith(")"):
                payload = payload[1:-1].strip()
            if payload:
                key = (param_order.get(name) or ["input"])[0]
                try:
                    payload = json.loads(payload)
                except (json.JSONDecodeError, TypeError, ValueError):
                    pass
                args = {key: payload}
                salvaged.append(name)
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    text = _BOX_RE.sub("", clean_reply)
    if THINK_CLOSE in text:
        text = text.split(THINK_CLOSE, 1)[1]
    text = text.replace(THINK_OPEN, "").replace(THINK_CLOSE, "")
    if calls:
        dm = len(salvaged)
        sys.stderr.write("[api] tool-calls: %d total, %d strict, %d de-mangled [%s]%s\n"
                         % (len(calls), len(calls) - dm, dm, "CLEAN" if dm == 0 else "DE-MANGLED",
                            (" -> " + ", ".join(salvaged)) if dm else ""))
        sys.stderr.flush()
    return text.strip(), calls


class StreamParser:
    def __init__(self, param_types=None, enable_tools=True, initial_thinking=False):
        self.param_types = param_types or {}
        self.enable_tools = bool(enable_tools)
        self.state = "THINKING" if initial_thinking else "TEXT"
        self.buf = ""
        self.stopped = False
        self.tc_index = 0
        self.call_id = None
        self.name = ""
        self.arg_key = ""
        self.first_arg = True

        markers = list(_CONTROL_MARKERS)
        if self.enable_tools:
            markers.extend([
                BOX_START, BOX_END, "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"
            ])
        self._all_markers = tuple(markers)
        self.MAX_LOOKAHEAD = max(len(m) for m in self._all_markers)

    def add_chunk(self, text):
        """Processes an incoming string chunk and returns a list of delta dictionaries."""
        if self.stopped or not text:
            return []
        self.buf += text
        deltas = []

        while True:
            if self.state == "TEXT":
                markers = list(_CONTROL_MARKERS)
                if self.enable_tools:
                    markers.append(BOX_START)
                pos, marker = _find_earliest_marker(self.buf, markers)
                if pos >= 0:
                    if pos > 0:
                        deltas.append({"content": self.buf[:pos]})
                    self.buf = self.buf[pos + len(marker):]
                    if marker in _STOP_TEMPLATE_TOKENS:
                        self.buf = ""
                        self.stopped = True
                        break
                    if marker in _STRIP_TEMPLATE_TOKENS or marker == THINK_CLOSE:
                        continue
                    if marker == BOX_START and self.enable_tools:
                        self.state = "TOOL_NAME"
                        self.call_id = "call_" + uuid.uuid4().hex[:24]
                        self.name = ""
                        self.first_arg = True
                        continue
                    if marker == THINK_OPEN:
                        self.state = "THINKING"
                        continue
                    continue
                hold = _pending_prefix_len(self.buf, markers)
                flush = len(self.buf) - hold
                if flush > 0:
                    deltas.append({"content": self.buf[:flush]})
                    self.buf = self.buf[flush:]
                break

            elif self.state == "THINKING":
                markers = list(_STOP_TEMPLATE_TOKENS) + list(_STRIP_TEMPLATE_TOKENS) + [THINK_CLOSE, THINK_OPEN]
                pos, marker = _find_earliest_marker(self.buf, markers)
                if pos >= 0:
                    if pos > 0:
                        deltas.append({"reasoning_content": self.buf[:pos]})
                    self.buf = self.buf[pos + len(marker):]
                    if marker in _STOP_TEMPLATE_TOKENS:
                        self.buf = ""
                        self.stopped = True
                        break
                    if marker == THINK_CLOSE:
                        self.state = "TEXT"
                    continue
                hold = _pending_prefix_len(self.buf, markers)
                flush = len(self.buf) - hold
                if flush > 0:
                    deltas.append({"reasoning_content": self.buf[:flush]})
                    self.buf = self.buf[flush:]
                break

            elif self.state == "TOOL_NAME":
                pos_ak = self.buf.find("<arg_key>")
                pos_end = self.buf.find(BOX_END)
                
                pos = -1
                next_state = None
                marker_len = 0
                
                if pos_ak >= 0:
                    pos = pos_ak
                    next_state = "TOOL_KEY"
                    marker_len = len("<arg_key>")
                
                if pos_end >= 0 and (pos == -1 or pos_end < pos):
                    pos = pos_end
                    next_state = "TEXT"
                    marker_len = len(BOX_END)
                
                if pos >= 0:
                    self.name = self.buf[:pos].strip()
                    self.buf = self.buf[pos + marker_len:]
                    self.state = next_state
                    
                    deltas.append({
                        "tool_calls": [{
                            "index": self.tc_index,
                            "id": self.call_id,
                            "type": "function",
                            "function": {"name": self.name, "arguments": "{"}
                        }]
                    })
                    
                    if next_state == "TEXT":
                        deltas.append({
                            "tool_calls": [{
                                "index": self.tc_index,
                                "function": {"arguments": "}"}
                            }]
                        })
                        self.tc_index += 1
                    else:
                        self.arg_key = ""
                    continue
                else:
                    break # Buffer more for tool name (usually very short)

            elif self.state == "TOOL_WAIT_KEY":
                pos_ak = self.buf.find("<arg_key>")
                pos_end = self.buf.find(BOX_END)
                
                pos = -1
                next_state = None
                marker_len = 0
                
                if pos_ak >= 0:
                    pos = pos_ak
                    next_state = "TOOL_KEY"
                    marker_len = len("<arg_key>")
                
                if pos_end >= 0 and (pos == -1 or pos_end < pos):
                    pos = pos_end
                    next_state = "TEXT"
                    marker_len = len(BOX_END)
                
                if pos >= 0:
                    self.buf = self.buf[pos + marker_len:]
                    self.state = next_state
                    
                    if next_state == "TEXT":
                        deltas.append({
                            "tool_calls": [{
                                "index": self.tc_index,
                                "function": {"arguments": "}"}
                            }]
                        })
                        self.tc_index += 1
                    else:
                        self.arg_key = ""
                    continue
                else:
                    break

            elif self.state == "TOOL_KEY":
                pos = self.buf.find("</arg_key>")
                if pos >= 0:
                    self.arg_key = self.buf[:pos].strip()
                    self.buf = self.buf[pos + len("</arg_key>"):]
                    self.state = "TOOL_WAIT_VAL"
                    continue
                else:
                    break

            elif self.state == "TOOL_WAIT_VAL":
                pos = self.buf.find("<arg_value>")
                if pos >= 0:
                    self.buf = self.buf[pos + len("<arg_value>"):]
                    self.state = "TOOL_VAL"
                    prefix = "" if self.first_arg else ", "
                    self.first_arg = False
                    
                    declared = self.param_types.get(self.name, {}).get(self.arg_key, "string")
                    key_str = json.dumps(self.arg_key)
                    if declared == "string":
                        deltas.append({
                            "tool_calls": [{
                                "index": self.tc_index,
                                "function": {"arguments": f"{prefix}{key_str}: \""}
                            }]
                        })
                    else:
                        deltas.append({
                            "tool_calls": [{
                                "index": self.tc_index,
                                "function": {"arguments": f"{prefix}{key_str}: "}
                            }]
                        })
                    continue
                else:
                    break

            elif self.state == "TOOL_VAL":
                pos = self.buf.find("</arg_value>")
                declared = self.param_types.get(self.name, {}).get(self.arg_key, "string")
                
                if pos >= 0:
                    chunk = self.buf[:pos]
                    self.buf = self.buf[pos + len("</arg_value>"):]
                    self.state = "TOOL_WAIT_KEY" # Wait for next key or BOX_END
                    
                    if declared == "string":
                        if chunk:
                            val_str = json.dumps(chunk)[1:-1]
                        else:
                            val_str = ""
                        deltas.append({
                            "tool_calls": [{
                                "index": self.tc_index,
                                "function": {"arguments": val_str + "\""}
                            }]
                        })
                    else:
                        # Emitting raw non-string JSON character sequence safely
                        deltas.append({
                            "tool_calls": [{
                                "index": self.tc_index,
                                "function": {"arguments": chunk}
                            }]
                        })
                    continue
                else:
                    flush = max(0, len(self.buf) - self.MAX_LOOKAHEAD)
                    if flush > 0:
                        chunk = self.buf[:flush]
                        self.buf = self.buf[flush:]
                        if declared == "string":
                            val_str = json.dumps(chunk)[1:-1]
                            deltas.append({
                                "tool_calls": [{
                                    "index": self.tc_index,
                                    "function": {"arguments": val_str}
                                }]
                            })
                        else:
                            deltas.append({
                                "tool_calls": [{
                                    "index": self.tc_index,
                                    "function": {"arguments": chunk}
                                }]
                            })
                    break

        return deltas

    def finalize(self):
        """Called at end of stream. Flushes remaining text and strips incomplete trailing templates."""
        if self.stopped:
            self.buf = ""
            return []
        deltas = []
        if self.state in ("TEXT", "THINKING") and self.buf:
            clean = _sanitize_plain_text(self.buf)
            if clean:
                key = "content" if self.state == "TEXT" else "reasoning_content"
                deltas.append({key: clean})
        elif self.state == "TOOL_VAL":
            declared = self.param_types.get(self.name, {}).get(self.arg_key, "string")
            if declared == "string" and self.buf:
                val_str = json.dumps(self.buf)[1:-1]
                deltas.append({
                    "tool_calls": [{
                        "index": self.tc_index,
                        "function": {"arguments": val_str}
                    }]
                })
            elif self.buf:
                deltas.append({
                    "tool_calls": [{
                        "index": self.tc_index,
                        "function": {"arguments": self.buf}
                    }]
                })

        # Cleanup dangling JSON formatting if aborted mid-tool call
        if self.state in ("TOOL_NAME", "TOOL_KEY", "TOOL_WAIT_VAL", "TOOL_WAIT_KEY"):
            deltas.append({"tool_calls": [{"index": self.tc_index, "function": {"arguments": "}"}}]})
        elif self.state == "TOOL_VAL":
            declared = self.param_types.get(self.name, {}).get(self.arg_key, "string")
            if declared == "string":
                deltas.append({"tool_calls": [{"index": self.tc_index, "function": {"arguments": "\"}"}}]})
            else:
                deltas.append({"tool_calls": [{"index": self.tc_index, "function": {"arguments": "}"}}]})

        self.buf = ""
        return deltas


def _render_tools_block(tools, tool_choice=None):
    forced = None
    if isinstance(tool_choice, dict):
        forced = ((tool_choice.get("function") or {}).get("name")
                  or tool_choice.get("name"))
        if forced:
            tools = [t for t in (tools or [])
                     if ((t.get("function", t) if isinstance(t, dict) else {}).get("name") == forced)]
    elif tool_choice == "none":
        tools = None
    if not tools:
        return ""
    lines = ["# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
             "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"]
    for tool in tools:
        fn = tool.get("function", tool) if isinstance(tool, dict) else {}
        clean = {k: v for k, v in fn.items() if k not in ("defer_loading", "strict")}
        lines.append(json.dumps(clean, ensure_ascii=False) + "\n")
    lines.append("</tools>\n\nFor each function call, output the function name and arguments "
                 "within the following XML format:\n<tool_call>{function-name}"
                 "<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>"
                 "<arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>")
    if forced:
        lines.append(f"\n\nYou must call the function `{forced}`. Do not answer directly.")
    elif tool_choice == "required":
        lines.append("\n\nYou must call one of the functions above. Do not answer directly.")
    return "".join(lines)


def render_chat_qwen35(messages, enable_thinking=False, tools=None):
    """Render the official Qwen3.5 ChatML template for the text path.

    The native engine receives raw prompt text, so this must be byte-compatible
    with the checkpoint's tokenizer template (<think> ID 248068 / </think> ID 248069).
    """
    if not isinstance(messages, list) or not messages:
        raise APIError(400, "`messages` must be a non-empty array.", "messages")
    if tools:
        raise APIError(400, "Tools are not supported for Qwen3.5 chat in this build.",
                       "tools", "unsupported_parameter")
    out = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise APIError(400, "Each message must be an object.", f"messages.{index}")
        role = message.get("role")
        if role in ("system", "developer"):
            if index != 0:
                raise APIError(400, "Qwen3.5 requires the system message to be first.",
                               f"messages.{index}.role", "unsupported_role")
            text = content_text(message.get("content"), f"messages.{index}.content")
            out.append(f"<|im_start|>system\n{text}<|im_end|>\n")
        elif role == "user":
            text = content_text(message.get("content"), f"messages.{index}.content")
            out.append(f"<|im_start|>user\n{text}<|im_end|>\n")
        elif role == "assistant":
            raw = message.get("content")
            text = content_text(raw, f"messages.{index}.content") if raw is not None else ""
            reasoning = message.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip():
                out.append("<|im_start|>assistant\n<think>\n" + reasoning.strip()
                           + "\n</think>\n\n" + text + "<|im_end|>\n")
            else:
                out.append(f"<|im_start|>assistant\n{text}<|im_end|>\n")
        elif role == "tool":
            raise APIError(400, "Tool responses are not supported for Qwen3.5 chat in this build.",
                           f"messages.{index}.role", "unsupported_role")
        else:
            raise APIError(400, f"Unsupported message role: {role!r}.",
                           f"messages.{index}.role", "unsupported_role")
    out.append("<|im_start|>assistant\n")
    out.append("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")
    return "".join(out)


def render_chat_chatml(messages, tools=None, tool_choice=None):
    """Render standard ChatML template for Qwen2.5, SmolLM2, and ChatML checkpoints."""
    if not isinstance(messages, list) or not messages:
        raise APIError(400, "`messages` must be a non-empty array.", "messages")
    tool_block = _render_tools_block(tools, tool_choice)
    out = []
    injected_tools = False
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise APIError(400, "Each message must be an object.", f"messages.{index}")
        role = message.get("role")
        if role in ("system", "developer"):
            text = content_text(message.get("content"), f"messages.{index}.content")
            if tool_block and not injected_tools:
                text = f"{text}\n\n{tool_block}".strip()
                injected_tools = True
            out.append(f"<|im_start|>system\n{text}<|im_end|>\n")
        elif role == "user":
            if tool_block and not injected_tools:
                out.append(f"<|im_start|>system\n{tool_block}<|im_end|>\n")
                injected_tools = True
            text = content_text(message.get("content"), f"messages.{index}.content")
            out.append(f"<|im_start|>user\n{text}<|im_end|>\n")
        elif role == "assistant":
            raw = message.get("content")
            text = content_text(raw, f"messages.{index}.content") if raw is not None else ""
            out.append(f"<|im_start|>assistant\n{text}<|im_end|>\n")
        elif role == "tool":
            text = content_text(message.get("content"), f"messages.{index}.content")
            out.append(f"<|im_start|>tool\n<tool_response>{text}</tool_response><|im_end|>\n")
        else:
            raise APIError(400, f"Unsupported message role: {role!r}.",
                           f"messages.{index}.role", "unsupported_role")
    if tool_block and not injected_tools:
        out.insert(0, f"<|im_start|>system\n{tool_block}<|im_end|>\n")
    out.append("<|im_start|>assistant\n")
    return "".join(out)


def render_chat_granite(messages, tools=None, tool_choice=None):
    """Render official IBM Granite role template."""
    if not isinstance(messages, list) or not messages:
        raise APIError(400, "`messages` must be a non-empty array.", "messages")
    tool_block = _render_tools_block(tools, tool_choice)
    out = []
    injected_tools = False
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise APIError(400, "Each message must be an object.", f"messages.{index}")
        role = message.get("role")
        if role in ("system", "developer"):
            text = content_text(message.get("content"), f"messages.{index}.content")
            if tool_block and not injected_tools:
                text = f"{text}\n\n{tool_block}".strip()
                injected_tools = True
            out.append(f"<|start_of_role|>system<|end_of_role|>{text}<|end_of_text|>\n")
        elif role == "user":
            if tool_block and not injected_tools:
                out.append(f"<|start_of_role|>system<|end_of_role|>{tool_block}<|end_of_text|>\n")
                injected_tools = True
            text = content_text(message.get("content"), f"messages.{index}.content")
            out.append(f"<|start_of_role|>user<|end_of_role|>{text}<|end_of_text|>\n")
        elif role == "assistant":
            raw = message.get("content")
            text = content_text(raw, f"messages.{index}.content") if raw is not None else ""
            out.append(f"<|start_of_role|>assistant<|end_of_role|>{text}<|end_of_text|>\n")
        elif role == "tool":
            text = content_text(message.get("content"), f"messages.{index}.content")
            out.append(f"<|start_of_role|>tool_response<|end_of_role|>{text}<|end_of_text|>\n")
        else:
            raise APIError(400, f"Unsupported message role: {role!r}.",
                           f"messages.{index}.role", "unsupported_role")
    if tool_block and not injected_tools:
        out.insert(0, f"<|start_of_role|>system<|end_of_role|>{tool_block}<|end_of_text|>\n")
    out.append("<|start_of_role|>assistant<|end_of_role|>")
    return "".join(out)


def render_chat(messages, enable_thinking=False, reasoning_effort=None, tools=None,
                tool_choice=None, chat_format="glm"):
    """Render the official chat template for the selected model family."""
    if chat_format == "qwen35":
        return render_chat_qwen35(messages, enable_thinking, tools)
    if chat_format == "chatml":
        return render_chat_chatml(messages, tools, tool_choice)
    if chat_format == "granite":
        return render_chat_granite(messages, tools, tool_choice)
    if chat_format != "glm":
        raise APIError(400, f"Unsupported chat template: {chat_format!r}.",
                       "chat_template", "unsupported_value")
    """Render the text-only subset of the official GLM-5.2 chat template."""
    if not isinstance(messages, list) or not messages:
        raise APIError(400, "`messages` must be a non-empty array.", "messages")
    prompt = ["[gMASK]<sop>"]
    if enable_thinking:
        effort = "High" if reasoning_effort == "high" else "Max"
        prompt.append(f"<|system|>Reasoning Effort: {effort}")
    forced = None
    if isinstance(tool_choice, dict):
        forced = ((tool_choice.get("function") or {}).get("name")
                  or tool_choice.get("name"))
        if forced:
            tools = [t for t in (tools or [])
                     if ((t.get("function", t) if isinstance(t, dict) else {}).get("name") == forced)]
    elif tool_choice == "none":
        tools = None                              # the client forbade tools: do not offer them
    if tools:
        # AUTHORITATIVE GLM-5.2 tool-declaration block (byte-matches chat_template.jinja): the
        # `# Tools` + <tools></tools> XML structure is what the model was trained on. A made-up
        # preamble makes it hallucinate other frameworks' syntax (e.g. `end_action`).
        prompt.append("<|system|>\n# Tools\n\nYou may call one or more functions to assist with the "
                      "user query.\n\nYou are provided with function signatures within <tools></tools> "
                      "XML tags:\n<tools>\n")
        for tool in tools:
            fn = tool.get("function", tool) if isinstance(tool, dict) else {}
            clean = {k: v for k, v in fn.items() if k not in ("defer_loading", "strict")}
            prompt.append(json.dumps(clean, ensure_ascii=False) + "\n")
        prompt.append("</tools>\n\nFor each function call, output the function name and arguments "
                      "within the following XML format:\n<tool_call>{function-name}"
                      "<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>"
                      "<arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>")
        if forced:
            prompt.append(f"\n\nYou must call the function `{forced}`. Do not answer directly.")
        elif tool_choice == "required":
            prompt.append("\n\nYou must call one of the functions above. Do not answer directly.")
    prev_tool = False
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise APIError(400, "Each message must be an object.", f"messages.{index}")
        role = message.get("role")
        if role in ("system", "developer"):
            prompt.append(f"<|system|>{content_text(message.get('content'), f'messages.{index}.content')}")
        elif role == "user":
            prompt.append(f"<|user|>{content_text(message.get('content'), f'messages.{index}.content')}")
        elif role == "assistant":
            # content may be null when the message is purely tool_calls
            raw = message.get("content")
            text = content_text(raw, f"messages.{index}.content") if raw is not None else ""
            prompt.append(f"<|assistant|><think></think>{text.strip()}")
            for tc in (message.get("tool_calls") or []):
                fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                prompt.append(BOX_START + (fn.get("name") or ""))
                for key, value in (args or {}).items():
                    prompt.append(f"<arg_key>{key}</arg_key><arg_value>"
                                  + (value if isinstance(value, str)
                                     else json.dumps(value, ensure_ascii=False)) + "</arg_value>")
                prompt.append(BOX_END)
        elif role == "tool":
            if not prev_tool:                       # one <|observation|> per consecutive tool run
                prompt.append("<|observation|>")
            prompt.append(TR_OPEN + content_text(message.get("content"), f"messages.{index}.content") + TR_CLOSE)
        else:
            raise APIError(400, f"Unsupported message role: {role!r}.",
                           f"messages.{index}.role", "unsupported_role")
        prev_tool = (role == "tool")
    prompt.append("<|assistant|><think>" if enable_thinking else
                  "<|assistant|><think></think>")
    return "".join(prompt)


def _parse_request_thinking_level(body):
    if "thinking_level" in body:
        val = body.get("thinking_level")
    elif "thinking" in body:
        val = body.get("thinking")
    else:
        return None
    if val is None:
        return None
    if isinstance(val, dict):
        val = val.get("level") if "level" in val else val.get("type")
    if isinstance(val, bool):
        return "high" if val else "none"
    if isinstance(val, int):
        if val == 0:
            raise APIError(
                400,
                "`thinking_level=low` (0) is disabled: partial-layer truncation is unsupported; use none, medium, or high",
                "thinking_level",
                "unsupported_value",
            )
        if val in (1, 2):
            return ("medium", "high")[val - 1]
        if val == 3:
            return "none"
        raise APIError(400, "`thinking_level` must be one of: none, medium, high", "thinking_level", "unsupported_value")
    s = str(val).lower().strip()
    if s in ("none", "off", "disabled", "3"):
        return "none"
    if s in ("low", "fast", "0"):
        raise APIError(
            400,
            "`thinking_level=low` is disabled: partial-layer truncation is unsupported; use none, medium, or high",
            "thinking_level",
            "unsupported_value",
        )
    if s in ("medium", "balanced", "1"):
        return "medium"
    if s in ("high", "deep", "cot", "2", "enabled"):
        return "high"
    raise APIError(400, "`thinking_level` must be one of: none, medium, high", "thinking_level", "unsupported_value")


def generation_options(body, limit):
    if body.get("n", 1) != 1:
        raise APIError(400, "Colibri currently supports `n=1` only.", "n", "unsupported_value")
    # `tools`/`functions` are handled by render_chat (declaration) + parse_tool_calls (output).
    choice = body.get("tool_choice")
    if choice is not None:
        if isinstance(choice, str):
            if choice not in ("auto", "none", "required"):
                raise APIError(400, "`tool_choice` must be one of \"auto\", \"none\", \"required\", "
                                    "or a function object.", "tool_choice", "unsupported_value")
        elif isinstance(choice, dict):
            name = (choice.get("function") or {}).get("name") or choice.get("name")
            if not name:
                raise APIError(400, "`tool_choice` function object must include a name.",
                               "tool_choice", "invalid_value")
            declared = [(t.get("function", t) if isinstance(t, dict) else {}).get("name")
                        for t in (body.get("tools") or body.get("functions") or [])]
            if name not in declared:
                raise APIError(400, f"`tool_choice` names {name!r}, which is not in `tools`.",
                               "tool_choice", "invalid_value")
        else:
            raise APIError(400, "`tool_choice` must be a string or a function object.",
                           "tool_choice", "invalid_value")
        if choice != "none" and not (body.get("tools") or body.get("functions")):
            raise APIError(400, "`tool_choice` requires `tools`.", "tool_choice", "invalid_value")
    if body.get("stop") is not None:
        raise APIError(400, "Custom stop sequences are not supported yet.", "stop", "unsupported_parameter")
    if body.get("logprobs"):
        raise APIError(400, "Log probabilities are not supported yet.", "logprobs", "unsupported_parameter")
    if body.get("frequency_penalty", 0) or body.get("presence_penalty", 0):
        raise APIError(400, "Token penalties are not supported yet.", None, "unsupported_parameter")
    if body.get("seed") is not None:
        raise APIError(400, "Per-request seeds are not supported yet.", "seed", "unsupported_parameter")
    response_format = body.get("response_format")
    if response_format not in (None, {"type": "text"}):
        raise APIError(400, "Only the default text response format is supported.",
                       "response_format", "unsupported_parameter")

    maximum = body.get("max_completion_tokens")
    maximum_param = "max_completion_tokens"
    if maximum is None:
        maximum = body.get("max_tokens")
        maximum_param = "max_tokens"
    if maximum is None:
        maximum = min(256, limit)
    temperature = body.get("temperature")
    top_p = body.get("top_p")
    temperature = 0.7 if temperature is None else temperature
    top_p = 0.9 if top_p is None else top_p
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1:
        raise APIError(400, f"`{maximum_param}` must be a positive integer.", maximum_param)
    if maximum > limit:
        maximum = limit   # clamp to the server's --max-tokens cap instead of 400 (#260): OpenAI
                          # clients (opencode/ai-sdk) default to large max_tokens; rejecting breaks them.
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or
            not math.isfinite(temperature) or not 0 <= temperature <= 2):
        raise APIError(400, "`temperature` must be between 0 and 2.", "temperature")
    if (isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or
            not math.isfinite(top_p) or not 0 < top_p <= 1):
        raise APIError(400, "`top_p` must be greater than 0 and at most 1.", "top_p")
    return maximum, float(temperature), float(top_p)


def read_engine_turn(stream, sentinel, on_bytes, process=None, stderr_tail=None):
    pending = b""
    while True:
        byte = stream.read(1)
        if byte == b"":
            stderr_msg = ""
            if stderr_tail is not None:
                # The engine's stderr is drained continuously (see Engine); the
                # post-mortem read below only sees what is still buffered.
                try:
                    stderr_msg = stderr_tail()
                except Exception:
                    stderr_msg = ""
            if not stderr_msg and process is not None and process.stderr:
                try:
                    err_bytes = process.stderr.read()
                    if err_bytes:
                        stderr_msg = err_bytes.decode("utf-8", "replace").strip()
                except Exception:
                    pass
            return_code = process.poll() if process else None
            if process is not None and return_code is None:
                try:
                    return_code = process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
            status_detail = ""
            if isinstance(return_code, int) and return_code < 0 and os.name == "nt":
                windows_status = return_code & 0xFFFFFFFF
                if windows_status == 0xC0000135:
                    status_detail = ": required runtime DLL not found; reinstall or update Qwanto Code"
                elif windows_status == 0xC0000139:
                    status_detail = ": incompatible runtime DLL entry point; reinstall or update Qwanto Code"
                else:
                    status_detail = f": Windows status 0x{windows_status:08X}"
            detail = f": {stderr_msg}" if stderr_msg else status_detail
            raise RuntimeError(f"qwnrun engine exited unexpectedly (code {return_code if return_code is not None else 'unknown'}){detail}")
        pending += byte
        if pending.endswith(sentinel):
            data = pending[:-len(sentinel)]
            if data:
                on_bytes(data)
            break
        if len(pending) > len(sentinel):
            on_bytes(pending[:-len(sentinel)])
            pending = pending[-len(sentinel):]

    fields = stream.readline().decode("utf-8", "replace").strip().split()
    if len(fields) < 5 or fields[0] != "STAT":
        raise RuntimeError(f"invalid engine status: {' '.join(fields)}")
    return {
        "completion_tokens": int(fields[1]),
        "tokens_per_second": float(fields[2]),
        "cache_hit_percent": float(fields[3]),
        "rss_gb": float(fields[4]),
        "prompt_tokens": int(fields[5]) if len(fields) > 5 else 0,
        "length_limited": bool(int(fields[6])) if len(fields) > 6 else False,
    }


class Engine:
    def __init__(self, executable, model, cap=8, max_tokens=1024, env=None, kv_slots=1,
                 runtime_config=None, ctx_size=4096):
        runtime_config = dict(runtime_config or {})
        backend = str(runtime_config.get("backend", "auto"))
        if backend not in ("cpu", "cuda", "auto"):
            raise ValueError("runtime backend must be cpu, cuda, or auto")
        if runtime_config.get("speculative_decoding") and runtime_config.get("draft_model"):
            raise ValueError("native MTP speculative decoding does not accept an external draft model")
        if runtime_config.get("fused_kernel"):
            raise ValueError("fused kernel execution is not implemented by qwnrun")
        runtime_config["backend"] = backend
        runtime_config.setdefault("context_size", int(ctx_size))
        runtime_config.setdefault("max_tokens", int(max_tokens))
        runtime_config.setdefault("threads", _default_runtime_threads())
        child_env = dict(env or os.environ, SNAP=str(model), SERVE="1", SERVE_BATCH="1",
                         CTX=str(runtime_config["context_size"]),
                         NGEN=str(runtime_config["max_tokens"]), KV_SLOTS=str(kv_slots),
                         # qwnrun watches this pid and exits when it disappears, so a
                         # crashed or force-killed gateway never leaves an engine behind.
                         QWN_PARENT_PID=str(os.getpid()))
        command = [str(executable), str(cap), "--backend", backend,
                   "--ctx-size", str(runtime_config["context_size"]),
                   "--max-tokens", str(runtime_config["max_tokens"])]
        option_map = (("gpu_device", "--gpu-device"), ("gpu_memory_budget_mb", "--gpu-memory-budget-mb"),
                      ("threads", "--threads"), ("draft_model", "--draft-model"),
                      ("draft_length", "--draft-length"),
                      ("min_acceptance_rate", "--min-acceptance-rate"),
                      ("maximum_rollback", "--maximum-rollback"),
                      ("kv_cache_mode", "--kv-cache"), ("quantization", "--quantization"),
                      ("kernel", "--kernel"), ("prefill_batch", "--prefill-batch"),
                      ("seed", "--seed"))
        for key, flag in option_map:
            value = runtime_config.get(key)
            if value is not None:
                command += [flag, str(value)]
        if runtime_config.get("speculative_decoding"):
            command.append("--speculative")
        self.process = subprocess.Popen(
            command, env=child_env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
            **_hidden_process_kwargs(),
        )
        self.write_lock = threading.Lock()
        self.pending_lock = threading.Lock()
        self.pending = {}
        self.next_request_id = 1
        self.closed = False
        self.dispatcher_error = None
        self.kv_slots = kv_slots
        self.runtime_config = runtime_config
        self.tiers = None
        self.hwinfo = None
        self.emap = None
        self.hits = None
        self.hits_seq = 0                      # latest "TIERS" snapshot from the engine
        # qwnrun writes ~3 KB of telemetry to stderr per request and a Windows
        # anonymous pipe buffers only 4 KiB. Without a reader the engine blocks
        # on its own stderr after a couple of requests and the gateway kills it
        # as "exited unexpectedly". Keep a bounded tail for diagnostics.
        self._stderr_tail = collections.deque(maxlen=200)
        self._stderr_lock = threading.Lock()
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, name="qwanto-engine-stderr", daemon=True)
        self._stderr_thread.start()
        read_engine_turn(self.process.stdout, READY, lambda _: None,
                         process=self.process, stderr_tail=self.stderr_tail)
        self.dispatcher = threading.Thread(target=self._dispatch_stdout,
                                            name="qwanto-stdout", daemon=True)
        self.dispatcher.start()

    def _drain_stderr(self):
        stream = getattr(self.process, "stderr", None)
        if stream is None:
            return
        try:
            for line in iter(stream.readline, b""):
                text = line.decode("utf-8", "replace").rstrip()
                if text:
                    with self._stderr_lock:
                        self._stderr_tail.append(text)
        except Exception:
            pass

    def stderr_tail(self, limit=1500):
        with self._stderr_lock:
            text = "\n".join(self._stderr_tail)
        return text[-limit:] if text else ""

    @staticmethod
    def _stats(fields):
        if len(fields) < 5 or fields[0] != "STAT":
            raise RuntimeError(f"invalid engine status: {' '.join(fields)}")
        stats = {
            "completion_tokens": int(fields[1]),
            "tokens_per_second": float(fields[2]),
            "tok_per_sec": float(fields[2]),
            "cache_hit_percent": float(fields[3]),
            "rss_gb": float(fields[4]),
            "prompt_tokens": int(fields[5]) if len(fields) > 5 else 0,
            "length_limited": bool(int(fields[6])) if len(fields) > 6 else False,
        }
        for field in fields[7:]:
            if "=" not in field:
                continue
            key, value = field.split("=", 1)
            if not key or not value:
                continue
            try:
                if value.lstrip("-").isdigit():
                    stats[key] = int(value)
                else:
                    stats[key] = float(value)
            except ValueError:
                stats[key] = value
        return stats

    def _fail_pending(self, error):
        with self.pending_lock:
            requests = list(self.pending.values())
            self.pending.clear()
        for events in requests:
            events.put(("error", error))

    def _read_exact(self, size):
        chunks = []
        remaining = size
        while remaining:
            chunk = self.process.stdout.read(remaining)
            if chunk == b"":
                raise RuntimeError("truncated engine DATA payload")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _dispatch_stdout(self):
        try:
            while True:
                line = self.process.stdout.readline()
                if line == b"":
                    raise RuntimeError("qwanto engine exited unexpectedly")
                fields = line.decode("utf-8", "replace").strip().split()
                if not fields:
                    continue
                kind = fields[0]
                if kind == "DATA" and len(fields) == 3:
                    request_id = fields[1]
                    size = int(fields[2])
                    if not 0 <= size <= 65536:
                        raise RuntimeError("invalid engine DATA size")
                    data = self._read_exact(size)
                    if self._read_exact(1) != b"\n":
                        raise RuntimeError("invalid engine DATA terminator")
                    with self.pending_lock:
                        events = self.pending.get(request_id)
                    if events is not None:
                        events.put(("data", data))
                elif kind == "DONE" and len(fields) >= 7:
                    request_id = fields[1]
                    stats = self._stats(fields[2:])
                    with self.pending_lock:
                        events = self.pending.pop(request_id, None)
                    if events is not None:
                        events.put(("done", stats))
                elif kind == "HWINFO" and len(fields) >= 7:
                    parts = " ".join(fields[6:]).split("|")
                    self.hwinfo = {"cores": int(fields[1]), "ram_total_gb": float(fields[2]),
                                   "ram_avail_gb": float(fields[3]), "gpus": int(fields[4]),
                                   "vram_total_gb": float(fields[5]),
                                   "cpu": parts[0].strip() if len(parts)>0 else "",
                                   "gpu": parts[1].strip() if len(parts)>1 else ""}
                elif kind == "EMAP" and len(fields) == 4:
                    self.emap = {"rows": int(fields[1]), "cols": int(fields[2]), "map": fields[3]}
                elif kind == "HITS" and len(fields) == 4:
                    self.hits = fields[3]
                    self.hits_seq += 1
                elif kind == "TIERS" and len(fields) >= 6:
                    self.tiers = {"vram": int(fields[1]), "ram": int(fields[2]),
                                  "disk": int(fields[3]), "vram_gb": float(fields[4]),
                                  "ram_gb": float(fields[5])}
                elif kind == "ERROR" and len(fields) >= 2:
                    request_id = fields[1]
                    message = " ".join(fields[2:]) or "engine request failed"
                    with self.pending_lock:
                        events = self.pending.pop(request_id, None)
                    if events is not None:
                        events.put(("error", RuntimeError(message)))
                else:
                    raise RuntimeError(f"invalid engine response: {' '.join(fields)}")
        except Exception as error:
            if not self.closed:
                self.dispatcher_error = error
                tail = self.stderr_tail()
                if tail:
                    print(f"[engine] stderr tail before failure:\n{tail}", file=sys.stderr)
                self._fail_pending(error)

    def generate(self, prompt, max_tokens, temperature, top_p, on_text, cache_slot=0,
                 cancelled=None, on_cancel=None, thinking_level=None):
        if isinstance(cache_slot, bool) or not isinstance(cache_slot, int) or not 0 <= cache_slot < self.kv_slots:
            raise APIError(400, "Invalid cache slot.", "cache_slot")
        payload = prompt.encode("utf-8")
        if b"\0" in payload:
            raise APIError(400, "NUL bytes are not supported in prompts.", "messages")
        decoder = codecs.getincrementaldecoder("utf-8")("replace")

        def decode(data):
            text = decoder.decode(data)
            if text:
                on_text(text)

        events = queue.Queue()
        with self.pending_lock:
            if self.closed:
                raise RuntimeError("colibri engine is shutting down")
            if self.dispatcher_error is not None:
                raise RuntimeError("colibri engine dispatcher stopped") from self.dispatcher_error
            if self.process.poll() is not None:
                raise RuntimeError("colibri engine is not running")
            request_id = str(self.next_request_id)
            self.next_request_id += 1
            self.pending[request_id] = events
        thinking_suffix = ""
        if thinking_level is not None:
            if thinking_level not in ("none", "medium", "high"):
                raise APIError(400, "`thinking_level` must be one of: none, medium, high", "thinking_level", "unsupported_value")
            thinking_suffix = f" thinking={thinking_level}"
        header = (f"SUBMIT {request_id} {cache_slot} {len(payload)} {max_tokens} "
                  f"{temperature:.8g} {top_p:.8g}{thinking_suffix}\n").encode()
        try:
            with self.write_lock:
                if self.process.poll() is not None:
                    raise RuntimeError("colibri engine is not running")
                self.process.stdin.write(header + payload + b"\n")
                self.process.stdin.flush()
        except Exception:
            with self.pending_lock:
                self.pending.pop(request_id, None)
            raise

        cancel_sent = False
        while True:
            kind, value = events.get()
            if kind == "data":
                if not cancel_sent:
                    decode(value)
                    if cancelled and cancelled():
                        cancel_sent = True
                        if on_cancel is not None:
                            on_cancel()
                        else:
                            with self.write_lock:
                                self.process.stdin.write(f"CANCEL {request_id}\n".encode())
                                self.process.stdin.flush()
            elif kind == "done":
                tail = decoder.decode(b"", final=True)
                if tail:
                    on_text(tail)
                return value
            elif cancel_sent:
                raise ClientCancelled()
            else:
                raise value

    def close(self):
        with self.pending_lock:
            if self.closed:
                return
            self.closed = True
        self._fail_pending(RuntimeError("qwanto engine is shutting down"))
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if self.dispatcher is not threading.current_thread():
            self.dispatcher.join(timeout=5)

    def abort(self):
        """Stop this worker immediately.  Used for cancellation/disconnect.

        qwnrun's line protocol cannot read CANCEL while it is generating, so
        the only prompt cancellation is to terminate the worker.  The pool
        creates a fresh process for the slot afterwards.
        """
        with self.pending_lock:
            self.closed = True
        self._fail_pending(RuntimeError("engine aborted"))
        if self.process.poll() is None:
            self.process.kill()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass


class EnginePool:
    """N isolated qwnrun workers, one per KV slot.

    Each worker owns its decoder, paged KV, GDN/conv state and tokenizer, so a
    slot can never observe another slot's state.  A cancelled or crashed
    worker is terminated and replaced; no request is retried silently.

    Multi-slot duplication is only enabled for the CPU backend.  CUDA workers
    would upload a full copy of the weights per slot, which can exhaust VRAM;
    that case fails explicitly instead of degrading into an OOM kill.
    """

    def __init__(self, executable, model, cap=8, max_tokens=1024, env=None,
                 slots=1, runtime_config=None, ctx_size=4096):
        if slots < 1:
            raise ValueError("slot count must be at least 1")
        backend = str((runtime_config or {}).get("backend", "auto"))
        if slots > 1 and backend != "cpu":
            raise RuntimeError(
                "multi-slot inference currently requires --backend cpu; "
                "CUDA slots would duplicate model weights in VRAM")
        self._args = (executable, model, cap, max_tokens, env, 1,
                      runtime_config, ctx_size)
        self.kv_slots = slots
        self._condition = threading.Condition()
        self._idle = [False] * slots
        self._closed = False
        self.workers = []
        try:
            for _ in range(slots):
                self.workers.append(Engine(*self._args))
        except Exception:
            for worker in self.workers:
                worker.close()
            raise
        self._idle = [True] * slots

    @property
    def closed(self):
        return self._closed

    @property
    def process(self):
        return self.workers[0].process if self.workers else None

    @property
    def tiers(self):
        return self.workers[0].tiers if self.workers else None

    @property
    def hwinfo(self):
        return self.workers[0].hwinfo if self.workers else None

    @property
    def emap(self):
        return self.workers[0].emap if self.workers else None

    @property
    def hits(self):
        return self.workers[0].hits if self.workers else None

    @property
    def hits_seq(self):
        return self.workers[0].hits_seq if self.workers else 0

    def stderr_tail(self, limit=1500):
        parts = [worker.stderr_tail(limit // max(1, len(self.workers)))
                 for worker in self.workers]
        return "\n".join(part for part in parts if part)[-limit:]

    def _acquire(self, preferred):
        with self._condition:
            while True:
                if self._closed:
                    raise RuntimeError("engine pool is shutting down")
                if self._idle[preferred]:
                    self._idle[preferred] = False
                    return preferred
                for index, idle in enumerate(self._idle):
                    if idle:
                        self._idle[index] = False
                        return index
                self._condition.wait(timeout=1.0)

    def _replace(self, index):
        old = self.workers[index]
        try:
            old.close()
        except Exception:
            pass
        try:
            self.workers[index] = Engine(*self._args)
        except Exception:
            self.workers[index] = old
            raise

    def generate(self, prompt, max_tokens, temperature, top_p, on_text,
                 cache_slot=0, cancelled=None, thinking_level=None):
        if isinstance(cache_slot, bool) or not isinstance(cache_slot, int) \
                or not 0 <= cache_slot < self.kv_slots:
            raise APIError(400, "Invalid cache slot.", "cache_slot")
        index = self._acquire(cache_slot)
        worker = self.workers[index]
        try:
            gen_kwargs = {"on_cancel": worker.abort}
            if thinking_level is not None:
                gen_kwargs["thinking_level"] = thinking_level
            return worker.generate(prompt, max_tokens, temperature, top_p,
                                   on_text, 0, cancelled,
                                   **gen_kwargs)
        except ClientCancelled:
            self._replace(index)
            raise
        except Exception:
            if (worker.closed or worker.process.poll() is not None or
                    worker.dispatcher_error is not None):
                self._replace(index)
            raise
        finally:
            with self._condition:
                self._idle[index] = True
                self._condition.notify_all()

    def close(self):
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify_all()
        for worker in self.workers:
            try:
                worker.close()
            except Exception:
                pass


def model_object(model_id, created):
    return {"id": model_id, "object": "model", "created": created, "owned_by": "qwanto"}


MODEL_ROOT.mkdir(parents=True, exist_ok=True)
download_manager = SafeDownloadManager(MODEL_ROOT)


class ConversionManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.status = "idle"
        self.source = ""
        self.output = ""
        self.quant = "q4_0"
        self.progress = 0
        self.stage = "idle"
        self.message = ""
        self.error = None
        self.start_time = 0
        self.elapsed = 0
        self.speed_mb_s = 0.0
        self.manifest = None
        self.cancel_event = threading.Event()
        self.overwrite = False

    def start_conversion(self, source, output, quant="q4_0", overwrite=False):
        with self.lock:
            if self.status == "converting":
                raise ValueError("A model conversion is already in progress.")
            self.status = "converting"
            self.source = str(source)
            self.output = str(output)
            self.quant = quant
            self.overwrite = bool(overwrite)
            self.progress = None
            self.stage = "inspect"
            self.message = "Inspecting source format; detailed tensor progress is unavailable until the converter reports it."
            self.error = None
            self.manifest = None
            self.cancel_event.clear()
            self.start_time = time.time()
            self.elapsed = 0
            self.speed_mb_s = 0.0
            
            t = threading.Thread(target=self._run, daemon=True)
            t.start()

    def cancel(self):
        self.cancel_event.set()

    def _run(self):
        try:
            source_path = Path(self.source).resolve()
            output_path = Path(self.output).resolve()
            if not _is_managed_model_source(source_path):
                raise AcquisitionError("Conversion sources must be inside the Qwanto model library or an explicitly managed folder.")
            if not _is_safe_path(output_path, allowed_dirs=[MODEL_ROOT]):
                raise AcquisitionError("Conversion output must remain inside the per-user Qwanto model library.")
            if self.cancel_event.is_set():
                raise AcquisitionError("Conversion cancelled by user")
            self.stage = "convert"
            self.message = f"Converting {source_path.name} to {output_path.name} ({self.quant}); detailed progress is unavailable from this converter."
            t0 = time.time()
            src_size = source_path.stat().st_size if source_path.is_file() else 0
            qwnrun = next((candidate for candidate in (
                Path(os.environ["QWANTO_QWNRUN"]) if os.environ.get("QWANTO_QWNRUN") else None,
                HERE / "qwnrun.exe", HERE / "qwnrun", PROJECT_ROOT / "c" / "qwnrun.exe", PROJECT_ROOT / "c" / "qwnrun"
            ) if candidate and candidate.is_file()), None)
            manifest = convert_to_qwn(source_path, output_path, self.quant, qwnrun=qwnrun,
                                      overwrite=self.overwrite,
                                      cancel_check=self.cancel_event.is_set)
            if self.cancel_event.is_set():
                raise AcquisitionError("Conversion cancelled by user")

            dur = max(0.01, time.time() - t0)
            out_size = output_path.stat().st_size if output_path.is_file() else 0
            with self.lock:
                self.status = "done"
                self.stage = "verified"
                self.progress = 100
                self.elapsed = round(dur, 2)
                self.speed_mb_s = round((src_size / (1024 * 1024)) / dur, 2) if src_size else None
                self.manifest = manifest
                smoke = manifest["native_smoke_test"]["status"]
                self.message = f"Converted and validated in {dur:.2f}s. Output size: {out_size / (1024 * 1024):.1f} MB. Native smoke test: {smoke}."
        except Exception as e:
            with self.lock:
                self.status = "cancelled" if self.cancel_event.is_set() else "error"
                self.stage = "cancelled" if self.cancel_event.is_set() else "error"
                self.error = str(e)
                self.message = f"Conversion failed: {e}"

    def get_status(self):
        with self.lock:
            cur_elapsed = self.elapsed
            if self.status == "converting" and self.start_time:
                cur_elapsed = round(time.time() - self.start_time, 2)
            return {
                "status": self.status,
                "source": self.source,
                "output": self.output,
                "quant": self.quant,
                "progress": self.progress,
                "stage": self.stage,
                "message": self.message,
                "error": self.error,
                "elapsed": cur_elapsed,
                "speed_mb_s": self.speed_mb_s,
                "manifest": self.manifest,
            }


conversion_manager = ConversionManager()

DEFAULT_PRESETS = [
    {
        "id": "balanced",
        "name": "Balanced Assistant",
        "system_prompt": "You are a helpful, respectful, and honest assistant.",
        "temperature": 0.7,
        "top_p": 0.9,
        "description": "General purpose conversational assistant with balanced creativity and accuracy."
    },
    {
        "id": "code_expert",
        "name": "Code Expert",
        "system_prompt": "You are an elite full-stack engineer and software architect. Write clean, production-ready, highly efficient, well-tested code.",
        "temperature": 0.1,
        "top_p": 0.95,
        "description": "Optimized for high-precision code generation, refactoring, and bug fixes."
    },
    {
        "id": "researcher",
        "name": "Deep Research & Analysis",
        "system_prompt": "You are a rigorous research analyst. Evaluate questions step-by-step, consider edge cases, and present structured conclusions.",
        "temperature": 0.3,
        "top_p": 0.9,
        "description": "Structured analytical reasoning with step-by-step evaluation."
    },
    {
        "id": "creative",
        "name": "Creative Writer",
        "system_prompt": "You are an imaginative creative writer and master wordsmith. Express ideas dynamically with rich language.",
        "temperature": 0.95,
        "top_p": 0.95,
        "description": "High creativity and expressive narrative generation."
    },
    {
        "id": "concise",
        "name": "Ultra-Concise",
        "system_prompt": "Be direct, factual, and extremely concise. Avoid intro and exit pleasantries.",
        "temperature": 0.4,
        "top_p": 0.8,
        "description": "Short, point-blank responses without conversational fluff."
    }
]


def load_presets():
    presets_file = Path(__file__).resolve().parent.parent / ".qwanto_presets.json"
    if presets_file.exists():
        try:
            with open(presets_file, "r", encoding="utf-8") as f:
                custom = json.load(f)
                if isinstance(custom, list) and len(custom) > 0:
                    return custom
        except Exception:
            pass
    return list(DEFAULT_PRESETS)


def save_presets(presets):
    presets_file = Path(__file__).resolve().parent.parent / ".qwanto_presets.json"
    try:
        with open(presets_file, "w", encoding="utf-8") as f:
            json.dump(presets, f, indent=2)
    except Exception as e:
        print(f"[presets] Warning: Could not save presets: {e}", file=sys.stderr)


class ResponseCache:
    """Production-grade LRU Semantic Response Cache for zero-latency LLM completions."""
    def __init__(self, max_entries=256, ttl_seconds=3600):
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.cache = {}

    def _make_key(self, prompt: str, temperature: float, top_p: float, model: str,
                  max_tokens=None, thinking_level=None, enable_thinking=False) -> str:
        content = json.dumps({
            "p": prompt, "t": temperature, "top_p": top_p,
            "m": model, "n": max_tokens, "tl": thinking_level,
            "et": bool(enable_thinking),
        }, sort_keys=True)
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def get(self, prompt: str, temperature: float, top_p: float, model: str,
            max_tokens=None, thinking_level=None, enable_thinking=False):
        if temperature > 0.0:
            return None
        key = self._make_key(prompt, temperature, top_p, model, max_tokens, thinking_level, enable_thinking)
        if key in self.cache:
            entry, ts = self.cache[key]
            if time.time() - ts <= self.ttl_seconds:
                return entry
            else:
                del self.cache[key]
        return None

    def put(self, prompt: str, temperature: float, top_p: float, model: str,
            response_obj: dict, max_tokens=None, thinking_level=None, enable_thinking=False):
        if temperature > 0.0:
            return
        key = self._make_key(prompt, temperature, top_p, model, max_tokens, thinking_level, enable_thinking)
        if len(self.cache) >= self.max_entries:
            oldest_key = min(self.cache.keys(), key=lambda k: self.cache[k][1])
            del self.cache[oldest_key]
        self.cache[key] = (response_obj, time.time())


class APIServer(ThreadingHTTPServer):
    daemon_threads = True
    # socketserver's default backlog is 5: with 8 concurrent clients the extra
    # connections are refused/reset before they reach a handler thread.
    request_queue_size = 128
    SETTINGS_FILE = Path(__file__).resolve().parent.parent / ".qwanto_settings.json"

    def __init__(self, address, engine, model_id, api_key=None, max_tokens=1024,
                 cors_origins=DEFAULT_CORS_ORIGINS, max_queue=8, queue_timeout=300,
                 kv_slots=1):
        super().__init__(address, APIHandler)
        self.engine = engine
        self.model_id = model_id
        self.backend = None
        self.active_backend = None
        self.proxy_url = None
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.scheduler = GenerationScheduler(max_queue, queue_timeout, kv_slots)
        self.kv_slots = kv_slots
        self.cors_origins = tuple(cors_origins)
        self.response_cache = ResponseCache()
        self.created = int(time.time())
        self.start_time = time.time()
        self.request_count = 0
        self.total_tokens_generated = 0
        self.total_prefix_reused_tokens = 0
        self.probe_cache = None
        self.request_history = collections.deque(maxlen=20)
        self.telemetry_lock = threading.Lock()
        self.last_runtime = {}
        
        self.engine_executable = None
        self.env = None
        self.cap = None
        self.runtime_proc = None
        self.host = address[0]
        self.port = address[1]
        self.model_path = ""
        self.max_queue = max_queue
        self.queue_timeout = queue_timeout
        self.resources = {"cpu": 100, "ram": 100, "vram": 100, "disk": 100}

    def _save_settings(self):
        import json
        try:
            data = {
                "model_id": self.model_id,
                "model_path": self.model_path,
                "backend": self.backend,
                "ctx_size": getattr(self, "ctx_size", 16384),
                "flash_attention": getattr(self, "flash_attention", True),
                "kv_cache_quant": getattr(self, "kv_cache_quant", "q4_0"),
                "runtime_backend": str(getattr(self, "runtime_config", {}).get("backend", "auto")),
                "runtime_kv_cache_mode": str(getattr(self, "runtime_config", {}).get("kv_cache_mode", "auto")),
                "prefill_batch": int(getattr(self, "runtime_config", {}).get("prefill_batch", 64)),
                "speculative_decoding": getattr(self, "speculative_decoding", False),
                "draft_model_path": getattr(self, "draft_model_path", ""),
            }
            with open(self.SETTINGS_FILE, "w") as f:
                json.dump(data, f)
            print(f"[settings] Saved: model_id={self.model_id!r} model_path={self.model_path!r} backend={self.backend!r} ctx_size={getattr(self, 'ctx_size', 16384)!r} flash_attention={data['flash_attention']!r} kv_cache_quant={data['kv_cache_quant']!r} speculative_decoding={data['speculative_decoding']!r}", file=sys.stderr)
        except Exception as e:
            print(f"[settings] Warning: Could not save settings: {e}", file=sys.stderr)

    def record_native_request(self, request_id, stats, started, first_data):
        """Record only measurements observed during this native request."""
        wall_seconds = max(0.0, time.monotonic() - started)
        first_data_ms = ((first_data - started) * 1000.0) if first_data is not None else None
        tokens = int(stats.get("completion_tokens", 0))
        measured_tps = stats.get("tok_per_sec")
        if measured_tps is None and tokens > 0 and wall_seconds > 0:
            measured_tps = tokens / wall_seconds
        process = getattr(self.runtime_proc, "process", None) or self.runtime_proc
        pid = getattr(process, "pid", None)
        runtime_keys = (
            "backend_actual", "config_backend", "kernel", "kernel_requested",
            "model_dtype", "active_threads", "context_size", "max_tokens",
            "actual_device",
            "seed", "kv_cache_mode", "kv_cache_mode_actual", "kv_cache_active",
            "kv_cache_algorithm", "kv_cache_kernel", "kv_cache_allocated_bytes",
            "kv_cache_kernel_count", "kv_cache_upload_bytes", "kv_cache_kernel_ms",
            "kv_cache_transfer_ms", "kv_cache_append_count", "kv_cache_attention_reads",
            "quantization", "temperature", "top_p",
            "thinking_mode", "decode_function", "gpu_matmul_count",
            "cuda_f32_gemv_count", "cuda_f32_router_gemv_count",
            "cpu_fallback_count", "gpu_kernel_launch_count", "gpu_projection_count",
            "gpu_upload_count", "gpu_upload_bytes", "gpu_resident_bytes",
            "unsupported_projection_count", "gpu_kernel_ms", "gpu_transfer_ms",
            "gpu_sync_ms", "cuda_kernel_type", "cuda_backend_reason",
            "cuda_dll_sha256", "dispatch_reason", "runtime_ready_ms",
            "prefix_reused_tokens", "kv_reset_ms",
            "speculative_status", "speculative_drafted", "speculative_accepted",
        )
        runtime_snapshot = {key: stats[key] for key in runtime_keys if key in stats}
        runtime_snapshot["pid"] = stats.get("pid", pid)
        runtime_snapshot["request_id"] = request_id
        reused_tokens = int(stats.get("prefix_reused_tokens", 0) or 0)
        with self.telemetry_lock:
            self.request_count += 1
            self.total_tokens_generated += tokens
            self.total_prefix_reused_tokens += reused_tokens
            self.last_runtime = dict(runtime_snapshot)
            self.request_history.append({
                "request_id": request_id,
                "tokens": tokens,
                "prefix_reused_tokens": reused_tokens,
                "duration_seconds": round(wall_seconds, 6),
                "tok_per_sec": round(float(measured_tps), 6) if measured_tps is not None else None,
                "ttft_ms": round(first_data_ms, 3) if first_data_ms is not None else None,
                "backend": self.backend or "unknown",
                "model_id": self.model_id or "unknown",
                "pid": pid,
                "runtime_config_snapshot": runtime_snapshot,
                "availability": {
                    "tok_per_sec": "measured" if measured_tps is not None else "unavailable: runtime did not report throughput",
                    "ttft_ms": "measured" if first_data_ms is not None else "unavailable: no DATA frame observed",
                },
            })

    @staticmethod
    def _load_settings():
        import json
        if os.environ.get("QWANTO_DISABLE_SETTINGS") == "1":
            return {}
        if not APIServer.SETTINGS_FILE.exists():
            print(f"[settings] No settings file found at {APIServer.SETTINGS_FILE}", file=sys.stderr)
            return {}
        try:
            with open(APIServer.SETTINGS_FILE) as f:
                data = json.load(f)
            mid = data.get("model_id", "")
            mp = data.get("model_path", "")
            # validate: if model_path is a directory, model_id should match dirname
            if mp and os.path.isdir(mp):
                dirname = os.path.basename(mp.rstrip("/\\"))
                if mid and mid != dirname:
                    print(f"[settings] WARNING: model_id={mid!r} inconsistent with path dir={dirname!r}, ignoring", file=sys.stderr)
                    return {}
            # validate: if model_path is a file, model_id should match filename
            if mp and os.path.isfile(mp):
                fname = os.path.basename(mp)
                if mid and mid != fname:
                    print(f"[settings] WARNING: model_id={mid!r} inconsistent with filename={fname!r}, ignoring", file=sys.stderr)
                    return {}
            print(f"[settings] Loaded: {data}", file=sys.stderr)
            return data
        except Exception as e:
            print(f"[settings] Error loading settings: {e}", file=sys.stderr)
            return {}

    def reload_backend(self, model_path, backend_type, backend_url=None, ctx_size=None,
                       accel=None, runtime_config=None):
        if backend_type in ("native", "qwn"):
            backend_type = "qwn"
        if backend_type in ("native", "qwn"):
            backend_type = "qwn"
        elif backend_type == "llama.cpp":
            backend_type = "llama-cpp"
        if backend_type not in ("qwn", "llama-cpp", "none"):
            raise ValueError(
                "Qwanto Native supports only validated .qwn containers or local GGUF models."
            )
        if backend_type == "llama-cpp" and model_path and not backend_url:
            entry, _ = orchestrator.resolve_gguf_entry(str(model_path))
            if not entry:
                raise ValueError("llama-cpp backend requires an existing .gguf model file or split-shard directory.")
            model_path = entry
        if backend_type == "qwn":
            candidate = Path(model_path).resolve()
            if candidate.suffix.lower() != ".qwn":
                raise ValueError("Only validated .qwn containers can be activated by the native gateway.")
            try:
                validation = verify_qwn_integrity(candidate, record_on_first_pass=False)
            except Exception as exc:
                raise ValueError(f"QWN validation failed: {exc}") from exc
            verified_sha256 = validation.get("sha256")
        else:
            verified_sha256 = None
        if accel and any(key in accel for key in ("flash_attention", "kv_cache_quant", "speculative_decoding", "draft_model_path")):
            raise ValueError("The QWN runtime exposes only its typed runtime_config; legacy acceleration flags are unsupported.")
        # 1. Gracefully close/terminate active backend runtime process
        if self.runtime_proc is not None:
            try:
                if hasattr(self.runtime_proc, "close"):
                    self.runtime_proc.close()
                elif hasattr(self.runtime_proc, "terminate"):
                    self.runtime_proc.terminate()
                    try:
                        self.runtime_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.runtime_proc.kill()
                        self.runtime_proc.wait(timeout=5)
            except Exception as e:
                print(f"Error closing previous runtime: {e}", file=sys.stderr)
            self.runtime_proc = None
        self.engine = None
        self.active_backend = None
        self.proxy_url = None
        
        # 2. Reset the scheduler
        self.scheduler.close()
        self.scheduler = GenerationScheduler(self.max_queue, self.queue_timeout, self.kv_slots)
        
        # 3. Store new settings
        self.model_path = model_path
        self.backend = backend_type
        self.model_id = os.path.basename(model_path.rstrip("/\\")) or model_path
        self.chat_format = detect_chat_format(model_path) if backend_type == "qwn" else "glm"
        if ctx_size is not None:
            self.ctx_size = int(ctx_size)
        elif runtime_config and runtime_config.get("context_size"):
            self.ctx_size = int(runtime_config["context_size"])
        elif not hasattr(self, "ctx_size"):
            self.ctx_size = 16384
        if runtime_config is not None:
            self.runtime_config = dict(runtime_config)
        else:
            self.runtime_config = getattr(self, "runtime_config", {
                "backend": "auto", "context_size": self.ctx_size,
                "max_tokens": self.max_tokens,
            })
        self.runtime_config["context_size"] = self.ctx_size
        self.runtime_config.setdefault("max_tokens", self.max_tokens)
        kv_mode = str(self.runtime_config.get("kv_cache_mode", "") or "").lower()
        if kv_mode == "fp16":
            self.kv_cache_quant = "f16" if backend_type == "llama-cpp" else "fp16"
        elif kv_mode == "q8":
            self.kv_cache_quant = "q8_0"
        elif kv_mode in ("turboquant-q4", "qwn-q4-kv", "q4_0"):
            self.kv_cache_quant = "q4_0"
        elif kv_mode == "auto":
            self.kv_cache_quant = "q4_0" if backend_type == "llama-cpp" else "fp16"
        if "speculative_decoding" in self.runtime_config:
            self.speculative_decoding = bool(self.runtime_config["speculative_decoding"])
        if backend_type == "llama-cpp" and not hasattr(self, "flash_attention"):
            self.flash_attention = True
        if accel:
            if "flash_attention" in accel:
                self.flash_attention = bool(accel["flash_attention"])
            if "kv_cache_quant" in accel:
                self.kv_cache_quant = str(accel["kv_cache_quant"])
            if "speculative_decoding" in accel:
                self.speculative_decoding = bool(accel["speculative_decoding"])
            if "draft_model_path" in accel:
                self.draft_model_path = str(accel["draft_model_path"] or "")
        
        # 4. Spawning new engine or process
        if backend_type in ("native", "qwn"):
            executable = _qwn_executable(self.engine_executable) if backend_type == "qwn" else self.engine_executable
            if backend_type == "qwn" and not Path(executable).exists():
                raise RuntimeError("qwnrun is not built; run: make -C c qwnrun")
            pool_env = dict(self.env or os.environ)
            if verified_sha256:
                pool_env["QWANTO_VERIFY_SHA256"] = "1"
                pool_env["QWANTO_EXPECTED_SHA256"] = verified_sha256
            self.engine = EnginePool(executable, model_path, self.cap,
                                     self.max_tokens, pool_env, self.kv_slots,
                                     self.runtime_config, self.ctx_size)
            self.runtime_proc = self.engine
            self.active_backend = NativeBackend("native", self)
        elif backend_type in ("llama-cpp", "llama.cpp"):
            if backend_url:
                self.proxy_url = backend_url
                self.runtime_proc = None
            else:
                allow_dl = os.environ.get("QWANTO_ALLOW_EXTERNAL_RUNTIME") == "1"
                llama_exe = _ensure_llama_server(allow_download=allow_dl)
                if not llama_exe:
                    raise RuntimeError("llama-server executable not found on PATH or in c/")
                threads = int((self.runtime_config or {}).get("threads") or _default_runtime_threads() or 8)
                proc, proxy_url = _spawn_llama_server(llama_exe, model_path, self.ctx_size, threads, server=self)
                self.runtime_proc = proc
                self.proxy_url = proxy_url
            self.active_backend = backends.LlamaCppBackend("llama-cpp", self.proxy_url)
        else:
            self.active_backend = NoneBackend("none", self)
        self._save_settings()


class NativeBackend(backends.Backend):
    def __init__(self, name: str, server: "APIServer"):
        super().__init__(name)
        self.server = server

    def capabilities(self) -> backends.BackendCapability:
        return backends.BackendCapability(
            streaming=True,
            tool_calls=True,
            structured_output=True,
            reasoning=True,
            cancellation=True,
            model_discovery=True
        )

    def health_check(self) -> bool:
        return self.server.engine is not None and not self.server.engine.closed

    def models(self) -> List[Dict[str, Any]]:
        return [{
            "id": self.server.model_id,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "qwanto",
            "capabilities": {
                "streaming": True,
                "tool_calls": True
            }
        }]

    def unload(self) -> bool:
        return False

    def chat_completions(self, body: Dict[str, Any], is_streaming: bool) -> Iterator[Union[Dict[str, Any], bytes]]:
        # This will be handled inside APIHandler natively to avoid deep refactoring
        # of the specialized `generation` queueing logic, but we formally expose the adapter.
        raise NotImplementedError("Native backend chat completion handled directly by APIHandler")

    def completions(self, body: Dict[str, Any], is_streaming: bool) -> Iterator[Union[Dict[str, Any], bytes]]:
        raise NotImplementedError("Native backend completion handled directly by APIHandler")

class NoneBackend(backends.Backend):
    def __init__(self, name: str, server: "APIServer"):
        super().__init__(name)
        self.server = server

    def capabilities(self) -> backends.BackendCapability:
        return backends.BackendCapability(
            streaming=True,
            tool_calls=False,
            structured_output=False,
            reasoning=False,
            cancellation=False,
            model_discovery=False
        )

    def health_check(self) -> bool:
        return True

    def models(self) -> List[Dict[str, Any]]:
        return []

    def chat_completions(self, body: Dict[str, Any], is_streaming: bool) -> Iterator[Union[Dict[str, Any], bytes]]:
        raise backends.BackendError(400, "No model is currently loaded. Please go to the 'Models' tab in the web console and load or download a model.", code="no_model_loaded")

    def completions(self, body: Dict[str, Any], is_streaming: bool) -> Iterator[Union[Dict[str, Any], bytes]]:
        raise backends.BackendError(400, "No model is currently loaded. Please go to the 'Models' tab in the web console and load or download a model.", code="no_model_loaded")

    def unload(self) -> bool:
        return True


class APIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "qwanto"

    def log_message(self, fmt, *args):
        sys.stderr.write("[api] %s - %s\n" % (self.address_string(), fmt % args))

    def send_json(self, status, body, request_id=None, headers=None):
        data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        if request_id:
            self.send_header("x-request-id", request_id)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.send_cors_headers()
        self.end_headers()
        self.wfile.write(data)

    def send_cors_headers(self):
        origin = self.headers.get("Origin")
        if not origin or ("*" not in self.server.cors_origins and origin not in self.server.cors_origins):
            return
        self.send_header("Access-Control-Allow-Origin", "*" if "*" in self.server.cors_origins else origin)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Expose-Headers",
                         "x-request-id, x-qwanto-queue-wait-ms, Retry-After")
        self.send_header("Access-Control-Max-Age", "600")
        if "*" not in self.server.cors_origins:
            self.send_header("Vary", "Origin")

    def proxy_request(self, target_url):
        import urllib.request
        import urllib.error
        url = target_url + self.path
        content_length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(content_length) if content_length > 0 else None
        headers = {}
        for k, v in self.headers.items():
            if k.lower() not in ('host', 'content-length', 'connection'):
                headers[k] = v
        req = urllib.request.Request(url, data=body, headers=headers, method=self.command)
        try:
            with urllib.request.urlopen(req) as resp:
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in ('transfer-encoding', 'connection', 'content-length'):
                        self.send_header(k, v)
                self.send_header('Connection', 'close')
                self.send_cors_headers()
                self.end_headers()
                while True:
                    chunk = resp.read(8192)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
        except urllib.error.HTTPError as e:
            self.send_response(e.code)
            for k, v in e.headers.items():
                if k.lower() not in ('transfer-encoding', 'connection', 'content-length'):
                    self.send_header(k, v)
            self.send_cors_headers()
            self.end_headers()
            self.wfile.write(e.read())
        except Exception as e:
            self.send_response(500)
            self.send_cors_headers()
            self.end_headers()
            self.wfile.write(str(e).encode())

    def require_auth(self):
        if self.server.api_key:
            import hmac
            provided = self.headers.get("Authorization", "")
            expected = f"Bearer {self.server.api_key}"
            if not hmac.compare_digest(provided, expected):
                raise APIError(401, "Invalid or missing API key.", None, "invalid_api_key",
                               "authentication_error")

    def read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise APIError(400, "Invalid Content-Length header.")
        if length < 1 or length > MAX_BODY:
            raise APIError(400, f"Request body must be between 1 and {MAX_BODY} bytes.")
        try:
            body = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise APIError(400, "Request body must be valid JSON.")
        if not isinstance(body, dict):
            raise APIError(400, "Request body must be a JSON object.")
        return body

    def check_model(self, body):
        model = body.get("model")
        if model is None:
            body["model"] = self.server.model_path or self.server.model_id
            return
        # Accept both model_id (basename) and full model_path
        model_basename = os.path.basename(model.rstrip("/\\"))
        if model_basename != self.server.model_id and model != self.server.model_id and model != self.server.model_path:
            raise APIError(404, f"The model `{model}` does not exist. Available: {self.server.model_id}", "model", "model_not_found")
        body["model"] = self.server.model_id

    WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"

    def serve_static(self, path):
        """Serve the built web UI (web/dist) so `coli web` is one process.
        Read-only, no auth (same trust level as /health), traversal-safe."""
        if path.startswith("/v1/") or path == "/health":
            return False
        if path == "/favicon.ico":
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.send_cors_headers()
            self.end_headers()
            return True
        base = self.WEB_DIST.resolve()
        if not base.is_dir():
            return False
        rel = unquote(path).lstrip("/") or "index.html"
        target = (base / rel).resolve()
        try:
            target.relative_to(base)
        except ValueError:
            target = None
        if target is None or not target.is_file():
            if path == "/" or "." not in rel:      # SPA fallback
                target = base / "index.html"
                if not target.is_file():
                    return False
            else:
                return False
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        self.send_cors_headers()
        self.end_headers()
        self.wfile.write(data)
        return True

    def do_GET(self):
        request_id = "req_" + uuid.uuid4().hex
        try:
            path = urlsplit(self.path).path
            if path == "/v1/qwanto/config":
                resources = getattr(self.server, "resources", {"cpu": 100, "ram": 100, "vram": 100, "disk": 100})
                caps = dataclasses.asdict(self.server.active_backend.capabilities()) if self.server.active_backend else {}
                web_search_ready = bool(
                    os.environ.get("QWANTO_ENABLE_WEB_SEARCH") == "1"
                    or os.environ.get("QWANTO_DESKTOP_SEARCH_TOKEN")
                )
                payload = {
                    "schema_version": GATEWAY_API_VERSION,
                    "model_id": self.server.model_id,
                    "model_path": getattr(self.server, "model_path", ""),
                    "backend": self.server.backend,
                    "ctx_size": getattr(self.server, "ctx_size", 16384),
                    "proxy_url": "",
                    "kv_slots": self.server.kv_slots,
                    "max_tokens": self.server.max_tokens,
                    "resources": resources,
                    "runtime_config": getattr(self.server, "runtime_config", {}),
                    "web_search_enabled": web_search_ready,
                    "attachments_enabled": True,
                    "thinking_levels": ["none", "medium", "high"],
                    "gguf_runtime_available": bool(_ensure_llama_server(allow_download=False)),
                    "capabilities": caps,
                    "acquisition": {"converter": True, "downloader": True,
                                    "desktop_sidecar": os.environ.get("QWANTO_DESKTOP_SIDECAR") == "1"}
                }
                self.send_json(200, payload, request_id)
                return
            if path == "/v1/qwanto/paths":
                custom_paths_file = MODEL_PATHS_FILE
                existing = []
                if custom_paths_file.exists():
                    try:
                        import json as _json
                        with open(custom_paths_file) as f:
                            existing = _json.load(f)
                    except Exception:
                        existing = []
                self.send_json(200, {"paths": existing}, request_id)
                return
            if path == "/v1/qwanto/models":
                models = []
                parent_paths = []
                
                # 1. Project models directory
                proj_models = MODEL_ROOT
                if proj_models.exists():
                    parent_paths.append(proj_models)
                
                # 2. Active model's parent directory
                active_path = getattr(self.server, "model_path", "")
                if active_path:
                    parent_dir = Path(active_path).parent
                    if parent_dir.exists() and parent_dir not in parent_paths:
                        parent_paths.append(parent_dir)
                
                # 3. Download destination directory
                dl_dest = getattr(download_manager, "dest_path", None)
                if dl_dest:
                    dl_dir = Path(dl_dest).parent if Path(dl_dest).is_file() else Path(dl_dest)
                    if dl_dir.exists() and dl_dir not in parent_paths:
                        parent_paths.append(dl_dir)
                
                # 4. QWANTO_MODEL_PATHS env var (semicolon-separated)
                extra_paths = os.environ.get("QWANTO_MODEL_PATHS", "")
                for ep in extra_paths.split(";"):
                    ep = ep.strip()
                    if ep:
                        p = Path(ep)
                        if p.exists() and p not in parent_paths:
                            parent_paths.append(p)
                
                # 5. Custom paths stored in config
                custom_paths_file = MODEL_PATHS_FILE
                if custom_paths_file.exists():
                    try:
                        import json as _json
                        with open(custom_paths_file) as f:
                            for cp in _json.load(f):
                                p = Path(cp)
                                if p.exists() and p not in parent_paths:
                                    parent_paths.append(p)
                    except Exception:
                        pass
                
                gguf_runnable = bool(_ensure_llama_server(allow_download=False))
                for p in parent_paths:
                    try:
                        for entry in p.iterdir():
                            if entry.is_file():
                                lower = entry.name.lower()
                                if lower.endswith(".qwn"):
                                    model = {"name": entry.name, "path": str(entry), "type": "qwn"}
                                    model.update(_describe_qwn(entry))
                                    models.append(model)
                                elif lower.endswith(".gguf"):
                                    model = {
                                        "name": entry.name, "path": str(entry), "type": "gguf",
                                        "compatibility_state": "conversion_source",
                                        "gguf_runnable": gguf_runnable,
                                        "qwn_validation": {"status": "not_applicable", "reason": "GGUF is a conversion input; convert and validate QWN before activation."},
                                        "format": "GGUF source artifact",
                                    }
                                    model.update(_model_file_metadata(entry))
                                    models.append(model)
                                elif lower.endswith(".safetensors"):
                                    model = {
                                        "name": entry.name, "path": str(entry), "type": "safetensors",
                                        "compatibility_state": "conversion_source",
                                        "qwn_validation": {"status": "not_applicable", "reason": "Convert to QWN before native activation."},
                                        "format": "Safetensors",
                                    }
                                    model.update(_model_file_metadata(entry))
                                    models.append(model)
                                elif lower.endswith(".pt") or lower.endswith(".pth") or lower.endswith(".bin"):
                                    model = {
                                        "name": entry.name, "path": str(entry), "type": "pytorch",
                                        "compatibility_state": "conversion_source",
                                        "qwn_validation": {"status": "not_applicable", "reason": "Convert to QWN before native activation."},
                                        "format": "PyTorch checkpoint",
                                    }
                                    model.update(_model_file_metadata(entry))
                                    models.append(model)
                            elif entry.is_dir():
                                bundle = _describe_model_bundle(entry)
                                if bundle is not None:
                                    model = {
                                        "name": entry.name,
                                        "path": str(entry),
                                        "type": "gguf_bundle",
                                    }
                                    model.update(bundle)
                                    models.append(model)
                                elif (entry / "tokenizer.json").exists() or any(f.name.endswith(".st") or f.name.endswith(".safetensors") for f in entry.iterdir()):
                                    model = {
                                        "name": entry.name,
                                        "path": str(entry),
                                        "type": "native"
                                    }
                                    model.update(_model_file_metadata(entry))
                                    models.append(model)
                    except Exception:
                        pass
                self.send_json(200, {
                    "schema_version": GATEWAY_API_VERSION,
                    "models": models,
                    "search_paths": [str(p) for p in parent_paths],
                    "recommendation": _model_recommendation(models),
                }, request_id)
                return
            if path == "/v1/qwanto/providers":
                self.send_json(200, {"providers": provider_catalog()}, request_id)
                return
            if path == "/v1/qwanto/model-presets":
                self.send_json(200, {"presets": model_preset_catalog()}, request_id)
                return
            if path == "/v1/qwanto/download/status":
                self.send_json(200, download_manager.get_status(), request_id)
                return

            if path == "/v1/qwanto/convert/status":
                self.send_json(200, conversion_manager.get_status(), request_id)
                return

            if path == "/v1/qwanto/presets":
                self.send_json(200, {"presets": load_presets()}, request_id)
                return

            if path == "/v1/qwanto/telemetry":
                uptime = time.time() - getattr(self.server, "start_time", time.time())
                mins, secs = divmod(int(uptime), 60)
                hrs, mins = divmod(mins, 60)
                uptime_fmt = f"{hrs}h {mins}m {secs}s" if hrs else f"{mins}m {secs}s"
                from resource_plan import memory_available, discover_gpus, physical_cpu_count
                import shutil
                gpus = discover_gpus()
                avail_mem = memory_available()
                disk_free = shutil.disk_usage(PROJECT_ROOT).free
                telemetry = {
                    "schema_version": GATEWAY_API_VERSION,
                    "request_count": getattr(self.server, "request_count", 0),
                    "total_tokens_generated": getattr(self.server, "total_tokens_generated", 0),
                    "total_prefix_reused_tokens": getattr(self.server, "total_prefix_reused_tokens", 0),
                    "uptime_seconds": round(uptime, 1),
                    "uptime_formatted": uptime_fmt,
                    "active_backend": self.server.backend or "none",
                    "model_id": self.server.model_id or "none",
                    "model_path": getattr(self.server, "model_path", ""),
                    "hardware": {
                        "cpu_cores": physical_cpu_count(),
                        "ram_available_gb": round(avail_mem / 1e9, 2),
                        "gpus_detected": len(gpus),
                        "gpu_names": [g["name"] for g in gpus] if gpus else [],
                        "disk_free_bytes": disk_free,
                    },
                    "recent_requests": list(getattr(self.server, "request_history", [])),
                    "runtime": dict(getattr(self.server, "last_runtime", {})),
                }
                self.send_json(200, telemetry, request_id)
                return

            if path == "/v1/qwanto/doctor":
                from doctor import run_doctor
                m_path = getattr(self.server, "model_path", None) or str(Path(__file__).resolve().parent.parent)
                eng_path = _qwn_executable(Path(__file__).resolve().parent / "qwnrun")
                report = run_doctor(model=m_path, engine_path=str(eng_path))
                self.send_json(200, report, request_id)
                return

            if path == "/v1/qwanto/probe":
                from doctor import probe_host_rates
                force_refresh = "refresh=1" in urlsplit(self.path).query
                if force_refresh or getattr(self.server, "probe_cache", None) is None:
                    eng_path = _qwn_executable(Path(__file__).resolve().parent / "qwnrun")
                    self.server.probe_cache = probe_host_rates(eng_path)
                self.send_json(200, dict(self.server.probe_cache or {"status": "unavailable"}), request_id)
                return

            if path == "/v1/qwanto/benchmarks":
                evidence_paths = (
                    PROJECT_ROOT / "benchmark_evidence.json",
                    HERE / "benchmark_evidence.json",
                    PROJECT_ROOT / "benchmarks" / "benchmark_evidence.json",
                )
                evidence = None
                evidence_source = None
                for evidence_path in evidence_paths:
                    if not evidence_path.is_file():
                        continue
                    try:
                        candidate = json.loads(evidence_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue
                    if candidate.get("evidence_classification") in {"MEASURED", "UNAVAILABLE", "INVALID", "TEST_FIXTURE", "EXPERIMENTAL", "PROJECTED"}:
                        evidence = candidate
                        evidence_source = str(evidence_path)
                        break
                self.send_json(200, {
                    "classification": evidence.get("evidence_classification") if evidence else "UNAVAILABLE",
                    "source": evidence_source,
                    "evidence": evidence,
                    "baseline": None,
                    "candidate": None,
                    "message": "No benchmark evidence artifact is available on this host." if evidence is None else None,
                }, request_id)
                return

            if path == "/v1/qwanto/security":
                allowed_origins = list(self.server.cors_origins)
                sec_report = {
                    "api_key_protected": bool(self.server.api_key),
                    "constant_time_auth": True,
                    "cors_wildcard": "*" in allowed_origins,
                    "cors_allowed_origins": allowed_origins,
                    "security_headers_active": True,
                    "path_traversal_protection": True,
                    "max_request_body_bytes": MAX_BODY,
                    "tls_proxy_supported": True
                }
                self.send_json(200, sec_report, request_id)
                return

            if path == "/v1/qwanto/intelligence/status":
                mem, skills, fb, ev = _get_intelligence_subsystem()
                stats = mem.get_stats() if mem else {}
                skill_list = skills.list_skills() if skills else []
                self.send_json(200, {
                    "status": "ready" if mem else "unavailable",
                    "memory": stats,
                    "skills_count": len(skill_list),
                    "skills": skill_list,
                }, request_id)
                return

            if path == "/v1/qwanto/intelligence/skills":
                _, skills, _, _ = _get_intelligence_subsystem()
                skill_list = skills.list_skills() if skills else []
                self.send_json(200, {"skills": skill_list}, request_id)
                return

            if path == "/health":
                is_loading = bool(getattr(self.server, "_loading", False))
                is_running = bool(not is_loading and self.server.model_path and self.server.active_backend)
                payload = {
                    "status": "loading" if is_loading else ("running" if is_running else "model_required"),
                    "gateway": "qwanto",
                    "api_version": GATEWAY_API_VERSION,
                    "gateway_version": GATEWAY_VERSION,
                    "model_state": "loading" if is_loading else ("running" if self.server.model_path else "model_required"),
                    "desktop_sidecar": os.environ.get("QWANTO_DESKTOP_SIDECAR") == "1",
                    "endpoints": {
                        "health": "/health",
                        "models": "/v1/models",
                        "config": "/v1/qwanto/config",
                        "telemetry": "/v1/qwanto/telemetry",
                    },
                    "scheduler": self.server.scheduler.snapshot(),
                    "kv_slots": self.server.kv_slots,
                }
                tiers = getattr(self.server.engine, "tiers", None) if self.server.engine else None
                if tiers: payload["tiers"] = tiers
                hwinfo = getattr(self.server.engine, "hwinfo", None) if self.server.engine else None
                if hwinfo: payload["hwinfo"] = hwinfo
                self.send_json(503 if is_loading else 200, payload, request_id)
                return
            if path == "/experts":
                eng = self.server.engine
                payload = {"rows": 0, "cols": 0, "map": "", "hits": "", "seq": 0}
                if eng and getattr(eng, "emap", None):
                    payload.update(eng.emap)
                    payload["hits"] = eng.hits or ""
                    payload["seq"] = eng.hits_seq
                self.send_json(200, payload, request_id)
                return
            if self.serve_static(path):
                return
            self.require_auth()
            if path == "/v1/models":
                try:
                    if self.server.active_backend is None:
                        self.send_json(200, {"object": "list", "data": [], "schema_version": GATEWAY_API_VERSION}, request_id)
                    else:
                        models = self.server.active_backend.models()
                        self.send_json(200, {"object": "list", "data": models, "schema_version": GATEWAY_API_VERSION}, request_id)
                except backends.BackendError as e:
                    raise APIError(e.status, e.message, code=e.code, error_type=e.error_type)
            elif path.startswith("/v1/models/") and unquote(path[11:]) == self.server.model_id:
                try:
                    models = self.server.active_backend.models()
                    for m in models:
                        if m["id"] == self.server.model_id:
                            self.send_json(200, m, request_id)
                            return
                    raise APIError(404, "Not found.", None, "not_found")
                except backends.BackendError as e:
                    raise APIError(e.status, e.message, code=e.code, error_type=e.error_type)
            else:
                raise APIError(404, "Not found.", None, "not_found")
        except APIError as error:
            self.send_json(error.status, error_object(error), request_id, error.headers)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.send_cors_headers()
        self.end_headers()

    def _ensure_backend_alive(self):
        backend = self.server.backend
        if backend not in ("llama-cpp", "llama.cpp") or not self.server.model_path:
            return True
        if self.server.proxy_url:
            parsed = urlsplit(self.server.proxy_url)
            url = f"{parsed.scheme}://{parsed.netloc}/health"
        else:
            url = "http://127.0.0.1:8080/health"
        proc = getattr(self.server, "runtime_proc", None)
        proc_dead = proc is not None and hasattr(proc, "poll") and proc.poll() is not None
        if not proc_dead:
            try:
                urllib.request.urlopen(url, timeout=2)
                return True
            except Exception:
                pass
        print(f"[api] llama-server not responding on {url}. Attempting restart...", file=sys.stderr)
        self.server.reload_backend(self.server.model_path, self.server.backend)
        if getattr(self.server, "runtime_proc", None) is None:
            print(f"[api] llama-server restart failed (server not running)", file=sys.stderr)
            return False
        if self.server.proxy_url:
            parsed = urlsplit(self.server.proxy_url)
            url = f"{parsed.scheme}://{parsed.netloc}/health"
        for _ in range(30):
            try:
                urllib.request.urlopen(url, timeout=2)
                print(f"[api] llama-server restarted successfully", file=sys.stderr)
                return True
            except Exception:
                time.sleep(1)
        print(f"[api] llama-server restart timed out after 30s", file=sys.stderr)
        return False

    def _forward_to_backend(self, body, request_id, chat=True):
        stream = body.get("stream", False)
        backend_name = getattr(self.server.active_backend, 'name', 'unknown') if self.server.active_backend else 'none'
        proxy = getattr(self.server, 'proxy_url', '')
        if not self._ensure_backend_alive():
            raise APIError(502, "Backend is not available and could not be restarted.", code="backend_unavailable")
        print(f"[api] Forwarding chat to {backend_name} ({proxy}): stream={stream}, model={body.get('model','?')}", file=sys.stderr)
        try:
            if chat:
                it = self.server.active_backend.chat_completions(body, stream)
            else:
                it = self.server.active_backend.completions(body, stream)

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
                self.send_header("x-request-id", request_id)
                self.send_header("Connection", "close")
                self.close_connection = True
                self.send_cors_headers()
                self.end_headers()
                self._streaming = True
                for chunk in it:
                    if isinstance(chunk, bytes):
                        self.wfile.write(chunk)
                    else:
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self._streaming = False
            else:
                result = next(it)
                self.send_json(200, result, request_id)
        except backends.BackendError as e:
            print(f"[api] Backend error: {e.message} (code={e.code}, status={e.status})", file=sys.stderr)
            if stream and getattr(self, '_streaming', False):
                try:
                    self.wfile.write(f"data: {json.dumps({'error': {'message': e.message, 'code': e.code}})}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except Exception:
                    pass
                self._streaming = False
                return
            raise APIError(e.status, e.message, code=e.code, error_type=e.error_type)
        except Exception as e:
            print(f"[api] Forward error: {type(e).__name__}: {e}", file=sys.stderr)
            if stream and getattr(self, '_streaming', False):
                try:
                    self.wfile.write(f"data: {json.dumps({'error': {'message': str(e), 'code': 'upstream_error'}})}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except Exception:
                    pass
                self._streaming = False
                return
            raise

    def do_POST(self):
        request_id = "req_" + uuid.uuid4().hex
        try:
            self.require_auth()
            path = urlsplit(self.path).path
            print(f"[api] POST {path} (backend={self.server.backend}, model_id={self.server.model_id})", file=sys.stderr)

            if path == "/v1/qwanto/search":
                body = self.read_json()
                if not isinstance(body, dict):
                    raise APIError(400, "Body must be a JSON object.")
                expected_desktop_token = os.environ.get("QWANTO_DESKTOP_SEARCH_TOKEN")
                desktop_approved = bool(
                    expected_desktop_token
                    and self.headers.get("X-Qwanto-Desktop-Approval") == expected_desktop_token
                )
                web_opt_in = bool(
                    os.environ.get("QWANTO_ENABLE_WEB_SEARCH") == "1"
                    and body.get("consent") is True
                )
                if not desktop_approved and not web_opt_in:
                    raise APIError(403, "External search is available only through the approved desktop boundary or an explicitly consented web-search gateway.", code="desktop_approval_required")
                query = body.get("query") or ""
                max_results = body.get("max_results", 6)
                try:
                    max_results = max(1, min(10, int(max_results)))
                except (TypeError, ValueError):
                    max_results = 6
                from capabilities import web_search
                results = web_search(str(query), max_results=max_results)
                self.send_json(200, {"query": str(query), "results": results}, request_id)
                return

            if path == "/v1/qwanto/fetch":
                body = self.read_json()
                if not isinstance(body, dict):
                    raise APIError(400, "Body must be a JSON object.")
                expected_desktop_token = os.environ.get("QWANTO_DESKTOP_SEARCH_TOKEN")
                desktop_approved = bool(
                    expected_desktop_token
                    and self.headers.get("X-Qwanto-Desktop-Approval") == expected_desktop_token
                )
                web_opt_in = bool(
                    os.environ.get("QWANTO_ENABLE_WEB_SEARCH") == "1"
                    and body.get("consent") is True
                )
                if not desktop_approved and not web_opt_in:
                    raise APIError(403, "External URL fetch requires explicit web-search opt-in or desktop approval.", code="desktop_approval_required")
                url = body.get("url") or ""
                from capabilities import web_fetch
                self.send_json(200, web_fetch(str(url)), request_id)
                return

            if path == "/v1/qwanto/attach":
                body = self.read_json()
                if not isinstance(body, dict):
                    raise APIError(400, "Body must be a JSON object.")
                name = str(body.get("name") or "attachment")
                mime = str(body.get("mime") or "")
                data_b64 = str(body.get("data_base64") or "")
                import base64
                try:
                    payload = base64.b64decode(data_b64, validate=False)
                except Exception as exc:
                    raise APIError(400, f"Invalid base64 payload: {exc}")
                from capabilities import extract_attachment
                result = extract_attachment(name, payload, mime)
                self.send_json(200, result, request_id)
                return

            if path == "/v1/qwanto/transcribe":
                body = self.read_json()
                if not isinstance(body, dict):
                    raise APIError(400, "Body must be a JSON object.")
                name = str(body.get("name") or "audio")
                mime = str(body.get("mime") or "")
                data_b64 = str(body.get("data_base64") or "")
                import base64
                try:
                    payload = base64.b64decode(data_b64, validate=False)
                except Exception as exc:
                    raise APIError(400, f"Invalid base64 payload: {exc}")
                from capabilities import transcribe_audio
                self.send_json(200, transcribe_audio(name, payload, mime), request_id)
                return

            if path == "/v1/qwanto/agent":
                body = self.read_json()
                if not isinstance(body, dict):
                    raise APIError(400, "Body must be a JSON object.")
                request = body.get("request") or body.get("prompt") or ""
                history = body.get("history") or []
                from capabilities import run_agent
                be = self.server.active_backend
                def executor(payload):
                    return self._agent_step(payload, be, request, history)
                result = run_agent(request, history, executor)
                self.send_json(200, result, request_id)
                return

            if path == "/v1/qwanto/github/issues":
                body = self.read_json()
                if not isinstance(body, dict):
                    raise APIError(400, "Body must be a JSON object.")
                if body.get("consent") is not True:
                    raise APIError(400, "Explicit consent is required before creating a GitHub issue.", "consent")
                result = create_github_issue(body.get("title"), body.get("body"), body.get("category"))
                self.send_json(201, result, request_id)
                return

            if path == "/v1/qwanto/intelligence/memory/query":
                mem, _, _, _ = _get_intelligence_subsystem()
                if not mem:
                    raise APIError(503, "Intelligence memory is unavailable.")
                body = self.read_json()
                q = body.get("query", "")
                tier = body.get("tier")
                limit = int(body.get("limit", 5))
                items = mem.query(q, tier=tier, limit=limit)
                self.send_json(200, {
                    "query": q,
                    "count": len(items),
                    "items": [
                        {
                            "id": it.id,
                            "tier": it.tier,
                            "category": it.category,
                            "content": it.content,
                            "score": it.score,
                            "metadata": it.metadata,
                        }
                        for it in items
                    ]
                }, request_id)
                return

            if path == "/v1/qwanto/intelligence/memory/add":
                mem, _, _, _ = _get_intelligence_subsystem()
                if not mem:
                    raise APIError(503, "Intelligence memory is unavailable.")
                body = self.read_json()
                tier = body.get("tier", "knowledge")
                content = body.get("content", "")
                category = body.get("category", "general")
                meta = body.get("metadata", {})
                if tier == "knowledge":
                    item_id = mem.add_knowledge(content, category=category, metadata=meta)
                elif tier == "conversation":
                    item_id = mem.add_conversation_turn(
                        body.get("session_id", "default"),
                        body.get("role", "user"),
                        content,
                        metadata=meta
                    )
                elif tier == "experience":
                    item_id = mem.record_experience(
                        body.get("query", ""),
                        body.get("approach", ""),
                        body.get("outcome", ""),
                        body.get("lesson", ""),
                        body.get("success", True),
                        metadata=meta
                    )
                else:
                    raise APIError(400, f"Unsupported memory tier: {tier}")
                self.send_json(201, {"status": "created", "id": item_id, "tier": tier}, request_id)
                return

            if path == "/v1/qwanto/intelligence/feedback":
                _, _, fb, _ = _get_intelligence_subsystem()
                if not fb:
                    raise APIError(503, "Feedback manager is unavailable.")
                from intelligence.feedback import FeedbackSubmission
                body = self.read_json()
                sub = FeedbackSubmission(
                    prompt=body.get("prompt", ""),
                    response=body.get("response", ""),
                    rating=int(body.get("rating", 0)),
                    correction=body.get("correction"),
                    category=body.get("category", "general"),
                    session_id=body.get("session_id", "default"),
                )
                res = fb.process_feedback(sub)
                self.send_json(200, res, request_id)
                return

            if path == "/v1/qwanto/intelligence/evaluate":
                _, _, _, ev = _get_intelligence_subsystem()
                if not ev:
                    raise APIError(503, "Evaluator is unavailable.")
                eng = self.server.engine
                if not eng or not hasattr(eng, "generate"):
                    raise APIError(503, "No active model engine loaded for evaluation. Load a model first.", code="no_model_loaded")
                def runner(prompt_text):
                    out = []
                    eng.generate(prompt_text, 128, 0.0, 1.0, lambda c: out.append(c), 0, lambda: False)
                    return "".join(out)
                report = ev.evaluate(runner)
                import dataclasses
                self.send_json(200, dataclasses.asdict(report), request_id)
                return

            if path == "/v1/agentic/task":
                body = self.read_json()
                if not isinstance(body, dict):
                    raise APIError(400, "Body must be a JSON object.")
                task_prompt = body.get("task", "")
                tools = body.get("tools", [])
                max_workers = int(body.get("max_workers", 8))
                use_cache = bool(body.get("use_cache", True))
                thinking_level = _parse_request_thinking_level({"thinking_level": body.get("thinking_level", "medium")}) or "medium"
                session_id = body.get("session_id")
                if not getattr(self.server, "model_path", None):
                    raise APIError(
                        503,
                        "No active verified model is loaded. Load a verified .qwn model first.",
                        "model_path",
                        "model_not_loaded",
                    )
                try:
                    model_target = Path(self.server.model_path).resolve()
                    verify_qwn_integrity(model_target, record_on_first_pass=False)
                except AcquisitionError as exc:
                    raise APIError(400, f"Model integrity check failed: {exc}", "model_path", "invalid_model")
                try:
                    from tools.qwn_agentic import OptimizedAgent
                    agent = OptimizedAgent(model_path=model_target, max_workers=max_workers)
                    result = agent.process_task(
                        task_prompt=task_prompt,
                        tools=tools,
                        session_id=session_id,
                        thinking_level=thinking_level
                    )
                    self.send_json(200, {
                        "result": result,
                        "performance": {
                            "total_time": result["elapsed_seconds"],
                            "tools_executed": result["tools_count"],
                            "cache_hit_rate": result["cache_hit_rate"],
                            "ttft_reduction": f"{result['ttft_saved_pct']:.0f}%"
                        }
                    }, request_id)
                except Exception as e:
                    raise APIError(500, f"Agentic execution failed: {e}")
                return

            if path == "/v1/autopilot/generate":
                body = self.read_json()
                if not isinstance(body, dict):
                    raise APIError(400, "Body must be a JSON object.")
                prompt = body.get("prompt", "")
                mode = body.get("mode", "balanced")
                task_type = body.get("task_type")
                tools = body.get("tools")
                max_tokens = int(body.get("max_tokens", 64))
                raw_thinking = body.get("thinking_level", "auto")
                thinking_level = "auto" if raw_thinking == "auto" else (_parse_request_thinking_level({"thinking_level": raw_thinking}) or "none")

                if not getattr(self.server, "model_path", None):
                    raise APIError(
                        503,
                        "No active verified model is loaded. Load a verified .qwn model first.",
                        "model_path",
                        "model_not_loaded",
                    )
                try:
                    model_target = Path(self.server.model_path).resolve()
                    verify_qwn_integrity(model_target, record_on_first_pass=False)
                except AcquisitionError as exc:
                    raise APIError(400, f"Model integrity check failed: {exc}", "model_path", "invalid_model")
                try:
                    from tools.qwanto_autopilot import QwantoAutoPilot
                    pilot = QwantoAutoPilot(model_path=model_target, mode=mode)
                    resp = pilot.generate(
                        prompt=prompt,
                        task_type=task_type,
                        tools=tools,
                        max_tokens=max_tokens,
                        thinking_level=thinking_level
                    )
                    self.send_json(200, {
                        "text": resp.text,
                        "performance": {
                            "speedup": f"{resp.speedup}x",
                            "tokens_per_second": resp.tokens_per_second,
                            "active_optimizations": resp.active_optimizations,
                            "quality_score": resp.quality_score,
                            "memory_usage_gb": resp.memory_usage_gb,
                            "task_type": resp.task_type,
                            "thinking_level": resp.thinking_level
                        }
                    }, request_id)
                except Exception as e:
                    raise APIError(500, f"Autopilot execution failed: {e}")
                return

            if path == "/v1/qwanto/presets":
                body = self.read_json()
                if not isinstance(body, dict):
                    raise APIError(400, "Body must be a JSON object.")
                preset_id = body.get("id") or str(uuid.uuid4())[:8]
                new_preset = {
                    "id": preset_id,
                    "name": body.get("name") or "Custom Preset",
                    "system_prompt": body.get("system_prompt") or "",
                    "temperature": float(body.get("temperature", 0.7)),
                    "top_p": float(body.get("top_p", 0.9)),
                    "description": body.get("description") or "Custom user preset."
                }
                presets = load_presets()
                updated = False
                for i, p in enumerate(presets):
                    if p.get("id") == preset_id:
                        presets[i] = new_preset
                        updated = True
                        break
                if not updated:
                    presets.append(new_preset)
                save_presets(presets)
                self.send_json(200, {"status": "success", "preset": new_preset, "presets": presets}, request_id)
                return

            if path == "/v1/qwanto/presets/delete":
                body = self.read_json()
                preset_id = body.get("id") if isinstance(body, dict) else None
                if not preset_id:
                    raise APIError(400, "Missing preset id.", "id")
                presets = [p for p in load_presets() if p.get("id") != preset_id]
                save_presets(presets)
                self.send_json(200, {"status": "success", "presets": presets}, request_id)
                return

            if path == "/v1/qwanto/load":
                body = self.read_json()
                model_path = body.get("model_path")
                backend_type = body.get("backend", "auto")
                backend_url = body.get("backend_url")
                ctx_size = body.get("ctx_size")
                if not model_path:
                    raise APIError(400, "Missing model_path parameter.", "model_path")
                p = Path(model_path).resolve()
                server_model_dirs = [Path(self.server.model_path).resolve().parent] if getattr(self.server, "model_path", None) else []
                if not _is_safe_path(p, allowed_dirs=_configured_model_dirs() + [PROJECT_ROOT, MODEL_ROOT] + server_model_dirs):
                    raise APIError(403, "Model path is outside allowed directories.", "model_path")
                if not p.exists():
                    raise APIError(404, f"Path does not exist: {model_path}", "model_path")
                gguf_entry, _ = orchestrator.resolve_gguf_entry(str(p))
                if gguf_entry:
                    p = Path(gguf_entry).resolve()
                elif not p.is_file() or p.suffix.lower() not in (".qwn", ".gguf"):
                    if body.get("auto_convert") is True:
                        quant = str(body.get("quant", "q8_0"))
                        if quant not in ("q8_0", "q4_0", "hyper_vsq2", "hyper_vsq", "vsq_ultra", "vsq", "none"):
                            raise APIError(400, f"Unsupported quant: {quant}", "quant")
                        packed_dir = MODEL_ROOT / "packed"
                        packed_dir.mkdir(parents=True, exist_ok=True)
                        base = p.name if p.is_dir() else p.stem
                        dst_qwn = packed_dir / f"{base}_{quant}.qwn"
                        try:
                            convert_to_qwn(str(p), str(dst_qwn), quant=quant)
                            digest = sha256_file(dst_qwn)
                            register_verified_qwn(dst_qwn, expected_sha256=digest)
                        except Exception as exc:
                            raise APIError(400, f"Auto-conversion to .qwn failed: {exc}", "model_path", "conversion_failed")
                        p = dst_qwn.resolve()
                    else:
                        raise APIError(
                            400,
                            "Source artifacts are conversion inputs only. Convert and validate a .qwn container before activation (or set auto_convert=true).",
                            "model_path",
                            "qwn_required",
                        )
                if p.suffix.lower() == ".gguf":
                    llama_exe = _ensure_llama_server(allow_download=os.environ.get("QWANTO_ALLOW_EXTERNAL_RUNTIME") == "1")
                    if not llama_exe:
                        raise APIError(400, "llama-server is not available for GGUF loading.", "model_path", "runtime_unavailable")
                    runtime_config = dict(body.get("runtime_config") or {})
                    target_ctx = int(ctx_size) if ctx_size is not None else int(runtime_config.get("context_size", 16384))
                    if target_ctx <= 0:
                        raise APIError(400, "ctx_size must be positive.", "ctx_size")
                    runtime_config["context_size"] = target_ctx
                    runtime_config.setdefault("max_tokens", body.get("max_tokens", self.server.max_tokens))
                    try:
                        self.server.reload_backend(str(p), "llama-cpp", backend_url, ctx_size=target_ctx, runtime_config=runtime_config)
                        self.server._save_settings()
                    except Exception as e:
                        raise APIError(500, f"Failed to load GGUF model: {e}", "model_path")
                    self.send_json(200, {"status": "success", "model_id": self.server.model_id, "backend": self.server.backend}, request_id)
                    return
                runtime_config = body.get("runtime_config", {})
                if runtime_config is None:
                    runtime_config = {}
                if not isinstance(runtime_config, dict):
                    raise APIError(400, "runtime_config must be an object.", "runtime_config")
                runtime_config = dict(runtime_config)
                if "runtime_backend" in body:
                    runtime_config["backend"] = body["runtime_backend"]
                runtime_config.setdefault("context_size", ctx_size or 4096)
                runtime_config.setdefault("max_tokens", body.get("max_tokens", self.server.max_tokens))
                default_threads = _default_runtime_threads()
                if default_threads is not None:
                    runtime_config.setdefault("threads", default_threads)
                if runtime_config.get("backend", "auto") not in ("cpu", "cuda", "auto"):
                    raise APIError(400, "runtime_config.backend must be cpu, cuda, or auto.", "runtime_config.backend")
                for key in ("gpu_device", "threads", "seed", "gpu_memory_budget_mb"):
                    if (
                        key in runtime_config
                        and runtime_config[key] is not None
                        and (isinstance(runtime_config[key], bool) or int(runtime_config[key]) < 0)
                    ):
                        raise APIError(400, f"runtime_config.{key} must be non-negative.", f"runtime_config.{key}")
                if "gpu_memory_budget_mb" in runtime_config and int(runtime_config["gpu_memory_budget_mb"]) == 0:
                    raise APIError(400, "runtime_config.gpu_memory_budget_mb must be positive when provided.", "runtime_config.gpu_memory_budget_mb")
                for key in ("context_size", "max_tokens"):
                    if isinstance(runtime_config.get(key), bool) or int(runtime_config.get(key, 0)) <= 0:
                        raise APIError(400, f"runtime_config.{key} must be positive.", f"runtime_config.{key}")
                if runtime_config.get("kv_cache_mode", "fp16") not in (
                    "fp16", "q8", "turboquant-q4", "qwn-q4-kv", "turboquant-paper", "auto"
                ):
                    raise APIError(
                        400,
                        "kv_cache_mode must be fp16, q8, turboquant-q4, turboquant-paper, or auto.",
                        "runtime_config.kv_cache_mode",
                    )
                if "prefill_batch" in runtime_config:
                    pb = runtime_config["prefill_batch"]
                    if isinstance(pb, bool) or not isinstance(pb, int) or pb < 0 or pb > 128:
                        raise APIError(
                            400,
                            "runtime_config.prefill_batch must be an integer in 0..128.",
                            "runtime_config.prefill_batch",
                        )
                if runtime_config.get("quantization", "auto") not in ("auto", "q4_0", "hyper_vsq2", "fp16", "fp32"):
                    raise APIError(400, "Unsupported native quantization selection.", "runtime_config.quantization")
                if runtime_config.get("kernel", "auto") not in ("auto", "scalar", "avx2", "vnni"):
                    raise APIError(400, "Unsupported native CPU kernel selection.", "runtime_config.kernel")
                if runtime_config.get("speculative_decoding") and runtime_config.get("draft_model"):
                    raise APIError(400, "Native MTP speculative decoding does not accept runtime_config.draft_model.", "runtime_config.draft_model")
                if runtime_config.get("fused_kernel"):
                    raise APIError(400, "Fused kernel execution is not implemented by qwnrun.", "runtime_config.fused_kernel")
                try:
                    if body.get("register"):
                        validation = register_verified_qwn(
                            p,
                            expected_sha256=body.get("expected_sha256") or body.get("sha256"),
                        )
                    else:
                        validation = verify_qwn_integrity(
                            p,
                            expected_sha256=body.get("expected_sha256") or body.get("sha256"),
                            record_on_first_pass=False,
                        )
                except Exception as exc:
                    raise APIError(400, f"QWN integrity validation failed: {exc}", "model_path", "invalid_model")
                fit = _qwn_hardware_fit(
                    p.stat().st_size,
                    validation.get("info", {}),
                    int(runtime_config["context_size"]),
                )
                if fit.get("status") != "fit":
                    raise APIError(409, f"Model hardware-fit check failed: {fit.get('reason', 'Unavailable')}", "model_path", "hardware_fit_failed")
                qwn_exe = _qwn_executable(self.server.engine_executable)
                if not qwn_exe.is_file():
                    raise APIError(503, f"qwnrun is not available at {qwn_exe}", "model_path", "runtime_unavailable")
                accel = {}
                for key in ("flash_attention", "kv_cache_quant",
                            "speculative_decoding", "draft_model_path"):
                    if key in body:
                        accel[key] = body[key]
                if accel:
                    raise APIError(
                        400,
                        "Legacy acceleration flags are unsupported; use the typed runtime_config contract.",
                        "runtime_config",
                        "unsupported_runtime_option",
                    )
                if backend_type in ("auto", "native"):
                    backend_type = "qwn"
                try:
                    self.server.reload_backend(model_path, backend_type, backend_url, ctx_size=ctx_size,
                                               accel=accel or None, runtime_config=runtime_config)
                    self.server._save_settings()
                    self.send_json(200, {
                        "status": "success",
                        "model_id": self.server.model_id,
                        "backend": self.server.backend
                    }, request_id)
                except Exception as e:
                    raise APIError(500, f"Failed to load model: {str(e)}", "model_path")
                return

            if path == "/v1/qwanto/unload":
                try:
                    self.server.reload_backend("", "none")
                    self.send_json(200, {"status": "success", "model_id": None, "backend": "none"}, request_id)
                except Exception as exc:
                    raise APIError(500, f"Failed to stop the active model: {exc}", "model_path")
                return
                
            if path == "/v1/qwanto/download":
                body = self.read_json()
                url = body.get("url")
                provider = body.get("provider", "direct_https")
                filename = body.get("filename")
                dest_path_str = body.get("dest_path")
                try:
                    if provider == "huggingface":
                        manifest = HuggingFaceProvider.manifest(
                            body.get("repository", ""), filename or "",
                            revision=body.get("revision", "main"),
                            expected_size=body.get("expected_size"),
                            sha256=body.get("sha256"),
                            gated=bool(body.get("gated", False)),
                            license_url=body.get("license_url"),
                            license_confirmed=bool(body.get("license_confirmed", False)),
                        )
                    elif provider == "local_file":
                        manifest = LocalFileProvider.manifest(body.get("path", ""), expected_sha256=body.get("sha256"))
                    else:
                        if not url:
                            raise AcquisitionError("Missing url parameter.")
                        parsed = urlsplit(url)
                        approved_hosts = {str(host).lower().rstrip(".") for host in body.get("allowed_hosts", []) if host}
                        if not approved_hosts and parsed.hostname == "huggingface.co":
                            approved_hosts = {"huggingface.co"}
                        manifest = DirectHttpsProvider.manifest(
                            url, filename, allowed_hosts=approved_hosts,
                            allow_localhost_http=bool(body.get("allow_localhost_http", False)) and os.environ.get("QWANTO_ALLOW_LOCALHOST_HTTP_TESTS") == "1",
                            expected_size=body.get("expected_size"), sha256=body.get("sha256"),
                        )
                    library = MODEL_ROOT
                    inferred_name = manifest.filename
                    dest_path = library / inferred_name
                    if dest_path_str:
                        requested = Path(dest_path_str)
                        if not requested.is_absolute():
                            requested = library / requested
                        if requested.is_dir() or not requested.suffix:
                            requested = requested / inferred_name
                        dest_path = requested
                    dest_path = dest_path.resolve()
                    if not _is_safe_path(dest_path, allowed_dirs=[library]):
                        raise AcquisitionError("Downloaded artifacts must remain inside the per-user Qwanto model library.")
                    download_manager.start_download(
                        manifest, dest_path,
                        overwrite=bool(body.get("overwrite", False)),
                        allow_localhost_http=bool(body.get("allow_localhost_http", False)) and os.environ.get("QWANTO_ALLOW_LOCALHOST_HTTP_TESTS") == "1",
                    )
                    self.send_json(200, {"status": "started", "manifest": manifest.to_dict(), "message": f"Downloading {manifest.filename} into the local model library."}, request_id)
                except Exception as e:
                    raise APIError(400, str(e), "url")
                return

            if path == "/v1/qwanto/download/preset":
                body = self.read_json()
                preset_id = str(body.get("preset_id") or "")
                try:
                    preset, manifests = model_preset_manifests(preset_id)
                    requested = body.get("dest_path")
                    destination = MODEL_ROOT / preset_id if not requested else Path(str(requested))
                    if not destination.is_absolute():
                        destination = MODEL_ROOT / destination
                    destination = destination.resolve()
                    if not _is_safe_path(destination, allowed_dirs=[MODEL_ROOT]):
                        raise AcquisitionError("Downloaded artifacts must remain inside the per-user Qwanto model library.")
                    download_manager.start_bundle(
                        preset_id,
                        manifests,
                        destination=destination,
                        metadata={
                            "name": preset["name"],
                            "role": preset["role"],
                            "source_url": preset["source_url"],
                            "architecture": preset["architecture"],
                            "size_display": preset["size_display"],
                        },
                        overwrite=bool(body.get("overwrite", False)),
                    )
                    self.send_json(
                        200,
                        {
                            "status": "started",
                            "preset": preset,
                            "message": f"Downloading official model preset {preset['name']} into the local model library.",
                        },
                        request_id,
                    )
                except Exception as exc:
                    raise APIError(400, str(exc), "preset_id")
                return
                
            if path == "/v1/qwanto/download/cancel":
                download_manager.cancel()
                self.send_json(200, {"status": "success", "message": "Download cancellation requested."}, request_id)
                return
                
            if path == "/v1/qwanto/download/pause":
                download_manager.pause()
                self.send_json(200, {"status": "success", "message": "Download paused."}, request_id)
                return
                
            if path == "/v1/qwanto/download/resume":
                download_manager.resume()
                self.send_json(200, {"status": "success", "message": "Download resumed."}, request_id)
                return
                
            if path == "/v1/qwanto/download/config":
                body = self.read_json()
                connections = body.get("connections")
                speed_limit = body.get("speed_limit")
                if connections is not None:
                    download_manager.set_connections(int(connections))
                if speed_limit is not None:
                    download_manager.set_speed_limit(int(speed_limit))
                self.send_json(200, {"status": "success", "connections": download_manager.connections, "speed_limit": download_manager.speed_limit}, request_id)
                return
                
            if path == "/v1/qwanto/convert":
                body = self.read_json()
                source = body.get("source")
                output = body.get("output")
                quant = body.get("quant", "q4_0")
                if not source:
                    raise APIError(400, "Missing 'source' model parameter.", "source")
                p = Path(source)
                if not p.exists():
                    raise APIError(404, f"Source model does not exist: {source}", "source")
                if not output:
                    output = str(MODEL_ROOT / f"{p.stem if p.is_file() else p.name}.qwn")
                try:
                    from model_acquisition import detect_source_format
                    if not _is_managed_model_source(p):
                        raise AcquisitionError("Select a source from the Qwanto library or add its folder under Managed model folders first.")
                    detect_source_format(p)
                    output_path = Path(output).resolve()
                    if not _is_safe_path(output_path, allowed_dirs=[MODEL_ROOT]):
                        raise AcquisitionError("Conversion output must remain inside the per-user Qwanto model library.")
                    if output_path.suffix.lower() != ".qwn":
                        raise AcquisitionError("Conversion output must use the .qwn extension.")
                    if output_path.exists() and not body.get("overwrite", False):
                        raise AcquisitionError("Refusing to overwrite an existing .qwn output without confirmation.")
                    conversion_manager.start_conversion(source, output, quant, overwrite=bool(body.get("overwrite", False)))
                    self.send_json(200, {"status": "started", "output": output, "message": f"Conversion started for {p.name}"}, request_id)
                except Exception as e:
                    raise APIError(400, str(e), "source")
                return

            if path == "/v1/qwanto/convert/cancel":
                conversion_manager.cancel()
                self.send_json(200, {"status": "success", "message": "Conversion cancellation requested."}, request_id)
                return

            if path == "/v1/qwanto/resources":
                body = self.read_json() if self.headers.get("content-length", "0") != "0" else {}
                if body:
                    resources = getattr(self.server, "resources", {"cpu": 100, "ram": 100, "vram": 100, "disk": 100})
                    for key in ("cpu", "ram", "vram", "disk"):
                        if key in body:
                            resources[key] = max(0, min(100, int(body[key])))
                    self.server.resources = resources
                    self.send_json(200, {"status": "success", "resources": resources}, request_id)
                else:
                    resources = getattr(self.server, "resources", {"cpu": 100, "ram": 100, "vram": 100, "disk": 100})
                    self.send_json(200, {"resources": resources}, request_id)
                return
                
            if path == "/v1/qwanto/delete":
                body = self.read_json()
                model_path = body.get("path")
                if not model_path:
                    raise APIError(400, "Missing path parameter.", "path")
                target = Path(model_path)
                if not _is_safe_path(target, allowed_dirs=[MODEL_ROOT]):
                    raise APIError(403, "Only files in the per-user Qwanto model library can be removed.", "path")
                if not target.exists():
                    raise APIError(404, "Model path not found.", "path")
                try:
                    import shutil
                    if target.is_dir():
                        shutil.rmtree(target)
                    else:
                        target.unlink()
                    self.send_json(200, {"status": "success", "message": f"Deleted {target}"}, request_id)
                except Exception as e:
                    raise APIError(500, f"Failed to delete: {str(e)}", "path")
                return
                
            if path == "/v1/qwanto/paths":
                body = self.read_json() if self.headers.get("content-length", "0") != "0" else {}
                custom_paths_file = MODEL_PATHS_FILE
                if body.get("action") == "add":
                    new_path = body.get("path")
                    if not new_path:
                        raise APIError(400, "Missing path parameter.", "path")
                    p = Path(new_path).expanduser().resolve()
                    if not p.exists() or not p.is_dir():
                        raise APIError(404, f"Path does not exist: {new_path}", "path")
                    existing = []
                    if custom_paths_file.exists():
                        try:
                            import json as _json
                            with open(custom_paths_file) as f:
                                existing = _json.load(f)
                        except Exception:
                            existing = []
                    if str(p) not in existing:
                        existing.append(str(p))
                        import json as _json
                        with open(custom_paths_file, "w") as f:
                            _json.dump(existing, f, indent=2)
                    self.send_json(200, {"status": "success", "paths": existing}, request_id)
                elif body.get("action") == "remove":
                    rm_path = body.get("path")
                    if not rm_path:
                        raise APIError(400, "Missing path parameter.", "path")
                    existing = []
                    if custom_paths_file.exists():
                        try:
                            import json as _json
                            with open(custom_paths_file) as f:
                                existing = _json.load(f)
                        except Exception:
                            existing = []
                    existing = [p for p in existing if p != rm_path]
                    import json as _json
                    with open(custom_paths_file, "w") as f:
                        _json.dump(existing, f, indent=2)
                    self.send_json(200, {"status": "success", "paths": existing}, request_id)
                else:
                    existing = []
                    if custom_paths_file.exists():
                        try:
                            import json as _json
                            with open(custom_paths_file) as f:
                                existing = _json.load(f)
                        except Exception:
                            existing = []
                    self.send_json(200, {"paths": existing}, request_id)
                return

            if path == "/v1/qwanto/models/verify":
                body = self.read_json() if self.headers.get("content-length", "0") != "0" else {}
                model_path = body.get("path") or body.get("model_path")
                if not model_path:
                    raise APIError(400, "Missing model path parameter.", "path")
                target = Path(model_path).resolve()
                server_model_dirs = [Path(self.server.model_path).resolve().parent] if getattr(self.server, "model_path", None) else []
                if not _is_safe_path(target, allowed_dirs=_configured_model_dirs() + [PROJECT_ROOT, MODEL_ROOT] + server_model_dirs):
                    raise APIError(403, "Model path is outside allowed directories.", "path")
                if not target.exists():
                    raise APIError(404, f"Model file not found: {model_path}", "path")
                if not target.is_file():
                    raise APIError(400, "Model path must be a file.", "path")

                if target.suffix.lower() != ".qwn":
                    self.send_json(200, {
                        "status": "incompatible_format",
                        "format": target.suffix.lower().lstrip(".") or "unknown",
                        "path": str(target),
                        "name": target.name,
                        "size_bytes": target.stat().st_size,
                        "size_formatted": f"{target.stat().st_size / (1024 ** 3):.2f} GB",
                        "qwn_validation": {
                            "status": "not_applicable",
                            "reason": f"File is a {target.suffix} artifact. Only .qwn containers can be executed by the native engine.",
                        },
                        "smoke_test": {
                            "status": "not_run",
                            "reason": "Native smoke testing requires a .qwn container.",
                        },
                        "supported_by_qwnrun": False,
                        "hardware_fit": {"status": "not_evaluated", "reason": "Non-QWN artifact."},
                    }, request_id)
                    return

                try:
                    validation = verify_qwn_integrity(
                        target,
                        expected_sha256=body.get("expected_sha256") or body.get("sha256"),
                        record_on_first_pass=False,
                    )
                    info = validation.get("info", {})
                    tensors = info.get("tensors", [])
                    tail_offset = info.get("tail_offset", 0)
                    tail_aligned = (tail_offset % 4096 == 0)
                    tensors_aligned = all(t.get("byte_offset", 0) % 4096 == 0 for t in tensors)
                    tensors_padded = all(t.get("byte_size", 0) % 64 == 0 for t in tensors)

                    qwn_exe = _qwn_executable(self.server.engine_executable)
                    t0 = time.perf_counter()
                    smoke = native_smoke_test(target, qwn_exe)
                    smoke_ms = round((time.perf_counter() - t0) * 1000, 2)
                    smoke["latency_ms"] = smoke_ms

                    fit = _qwn_hardware_fit(target.stat().st_size, info)
                    quant = _qwn_quantization(info)

                    self.send_json(200, {
                        "status": "verified" if (smoke.get("status") == "passed") else "failed",
                        "format": ".qwn container",
                        "path": str(target),
                        "name": target.name,
                        "size_bytes": target.stat().st_size,
                        "size_formatted": f"{target.stat().st_size / (1024 ** 3):.2f} GB",
                        "sha256": validation.get("sha256"),
                        "qwn_validation": {
                            "status": "passed",
                            "reason": "QWN container header (4KiB), tail block (4KiB-aligned), tensor offsets (4KiB-aligned), and 64-byte padding verified.",
                        },
                        "invariants": {
                            "header_size_bytes": 4096,
                            "tail_offset_aligned_4k": tail_aligned,
                            "all_tensors_aligned_4k": tensors_aligned,
                            "all_tensors_padded_64b": tensors_padded,
                            "container_version": info.get("version", 1),
                        },
                        "n_tensors": len(tensors),
                        "arch_dims": info.get("arch_dims"),
                        "quantization": quant,
                        "smoke_test": smoke,
                        "supported_by_qwnrun": bool(qwn_exe.is_file()) and smoke.get("status") == "passed",
                        "hardware_fit": fit,
                    }, request_id)
                except Exception as exc:
                    self.send_json(200, {
                        "status": "invalid_qwn",
                        "format": ".qwn container",
                        "path": str(target),
                        "name": target.name,
                        "size_bytes": target.stat().st_size,
                        "qwn_validation": {"status": "failed", "reason": str(exc)},
                        "smoke_test": {"status": "not_run", "reason": "Structural validation failed before execution."},
                        "supported_by_qwnrun": False,
                        "hardware_fit": {"status": "not_evaluated", "reason": "QWN validation failed."},
                    }, request_id)
                return

            body = self.read_json()
            self.check_model(body)
            
            if path == "/v1/chat/completions":
                be = self.server.active_backend
                if be and be.name == "native":
                    self.chat_completion(body, request_id)
                elif be and isinstance(be, backends.OpenAICompatibleBackend):
                    self._forward_to_backend(body, request_id, chat=True)
                elif be:
                    raise APIError(400, "Only a validated .qwn model can serve requests; source artifacts are conversion inputs only.", code="qwn_required")
                else:
                    raise APIError(503, "No active backend loaded. Load a model first.", code="no_backend")
            elif path == "/v1/completions":
                be = self.server.active_backend
                if be and be.name == "native":
                    self.completion(body, request_id)
                elif be and isinstance(be, backends.OpenAICompatibleBackend):
                    self._forward_to_backend(body, request_id, chat=False)
                elif be:
                    raise APIError(400, "Only a validated .qwn model can serve requests; source artifacts are conversion inputs only.", code="qwn_required")
                else:
                    raise APIError(503, "No active backend loaded. Load a model first.", code="no_backend")
            elif path == "/v1/messages":
                be = self.server.active_backend
                if be and be.name == "native":
                    self.messages_api(body, request_id)
                elif be:
                    raise APIError(400, "Only a validated .qwn model can serve requests; source artifacts are conversion inputs only.", code="qwn_required")
                else:
                    raise APIError(503, "No active backend loaded. Load a model first.", code="no_backend")
            else:
                raise APIError(404, "Not found.", None, "not_found")
        except APIError as error:
            self.send_json(error.status, error_object(error), request_id, error.headers)
        except ClientCancelled:
            pass
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            self.log_error("request failed: %s", error)
            api_error = APIError(500, "The qwanto engine failed to process the request.",
                                 None, "engine_error", "server_error")
            try:
                self.send_json(500, error_object(api_error), request_id)
            except OSError:
                pass

    def generation(self, body, prompt, request_id, chat):
        # QWANTO_DEBUG tees the engine transaction to stderr: 1 = decoded output stream only,
        # 2 = both sides (rendered prompt + output). render_chat already folds prior turns and
        # tool results into `prompt`, so level 2 is the full conversation the engine saw.
        try:
            dbg = int(os.environ.get("QWANTO_DEBUG", "0"))
        except ValueError:
            dbg = 0
        if dbg >= 2:
            sys.stderr.write(f"\n===== PROMPT [{request_id}] =====\n{prompt}\n===== OUTPUT [{request_id}] =====\n")
            sys.stderr.flush()
        maximum, temperature, top_p = generation_options(body, self.server.max_tokens)
        tools = (body.get("tools") or body.get("functions") or None) if chat else None
        if body.get("tool_choice") == "none":
            tools = None          # client forbade tools: never surface tool_calls
        cache_slot = body.get("cache_slot")
        if (cache_slot is not None and
                (isinstance(cache_slot, bool) or not isinstance(cache_slot, int) or
                 not 0 <= cache_slot < self.server.kv_slots)):
            raise APIError(400, f"`cache_slot` must be an integer between 0 and {self.server.kv_slots - 1}.",
                           "cache_slot")
        thinking_level = _parse_request_thinking_level(body)
        effort = body.get("reasoning_effort")
        if effort in ("low", "minimal"):
            raise APIError(
                400,
                f"`reasoning_effort={effort}` is disabled: use none, medium, high, or xhigh",
                "reasoning_effort",
                "unsupported_value",
            )
        enable_thinking_req = body.get("enable_thinking", effort not in (None, "none"))
        if chat and thinking_level is None:
            if effort in ("high", "xhigh"):
                thinking_level = "high"
            elif effort == "medium":
                thinking_level = "medium"
            elif enable_thinking_req:
                thinking_level = "high"
            else:
                thinking_level = "none"
        initial_thinking = bool(chat and (prompt.endswith("<think>") or prompt.endswith("<think>\n")))
        stream = body.get("stream", False)
        if not isinstance(stream, bool):
            raise APIError(400, "`stream` must be a boolean.", "stream")
        stream_options = body.get("stream_options") if stream else None
        if stream and stream_options is not None and not isinstance(stream_options, dict):
            raise APIError(400, "`stream_options` must be an object.", "stream_options")
        include_usage = bool((stream_options or {}).get("include_usage"))
        object_name = "chat.completion" if chat else "text_completion"
        id_prefix = "chatcmpl-" if chat else "cmpl-"
        completion_id = id_prefix + uuid.uuid4().hex
        created = int(time.time())

        if not stream and hasattr(self.server, "response_cache"):
            cached_resp = self.server.response_cache.get(
                prompt, temperature, top_p, self.server.model_id, maximum,
                thinking_level=thinking_level, enable_thinking=bool(enable_thinking_req),
            )
            if cached_resp:
                self.send_json(200, cached_resp, request_id, {"x-qwanto-cache-hit": "true"})
                return

        with self.server.scheduler.admit(self.client_disconnected, cache_slot) as admission:
            queue_wait, cache_slot = admission
            queue_headers = {"x-qwanto-queue-wait-ms": str(round(queue_wait * 1000))}
            generation_started = time.monotonic()
            first_data_time = [None]

            def observe_engine_data(chunk):
                if chunk and first_data_time[0] is None:
                    first_data_time[0] = time.monotonic()

            if not stream:
                output = []

                def emit_nonstream(chunk):
                    observe_engine_data(chunk)
                    output.append(chunk)

                stats = self.server.engine.generate(
                    prompt, maximum, temperature, top_p, emit_nonstream, cache_slot,
                    self.client_disconnected, thinking_level=thinking_level)
                self.server.record_native_request(request_id, stats, generation_started, first_data_time[0])
                text = "".join(output)
                length_finish = "length" if stats["length_limited"] else "stop"
                if chat:
                    content, reasoning, calls = parse_chat_output(
                        text, tools=tools, initial_thinking=initial_thinking,
                    )
                    message = {
                        "role": "assistant",
                        "content": (content or None) if calls else content,
                        "refusal": None,
                    }
                    if reasoning:
                        message["reasoning_content"] = reasoning
                    if calls:
                        message["tool_calls"] = calls
                    finish = "tool_calls" if calls else length_finish
                    choice = {"index": 0, "message": message, "logprobs": None, "finish_reason": finish}
                else:
                    choice = {"index": 0, "text": text, "logprobs": None, "finish_reason": length_finish}
                payload = {"id": completion_id, "object": object_name, "created": created,
                           "model": self.server.model_id, "choices": [choice], "usage": self.usage(stats)}
                if hasattr(self.server, "response_cache"):
                    self.server.response_cache.put(
                        prompt, temperature, top_p, self.server.model_id, payload, maximum,
                        thinking_level=thinking_level, enable_thinking=bool(enable_thinking_req),
                    )

                self.send_json(200, payload, request_id, queue_headers)
                return

            stream_object = "chat.completion.chunk" if chat else object_name
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
            self.send_header("x-request-id", request_id)
            for name, value in queue_headers.items(): self.send_header(name, value)
            self.send_cors_headers()
            self.end_headers()
            connected = True
            # KEEPALIVE: engine.generate() blocks SILENTLY during the (minutes-long) cold
            # prefill, and the client drops the socket after its idle timeout. A background pump
            # emits a reasoning_content "." delta (the channel that reliably resets the client's
            # timer and lands in the thinking panel, so answer content stays clean) whenever no
            # event has been written for KA_GAP seconds. All wfile writes share ka_lock so the
            # pump and event() never interleave; last_write gates the pump so it stays quiet
            # while real tokens are flowing (e.g. during decode).
            ka_lock = threading.Lock()
            last_write = [time.time()]
            ka_stop = threading.Event()
            KA_GAP = 10.0
            dbg_echo = dbg >= 1   # tee decoded tokens to stderr (QWANTO_DEBUG level parsed in generation())

            def event(choices, usage_marker=False):
                nonlocal connected
                if not connected:
                    return
                event_body = {"id": completion_id, "object": stream_object, "created": created,
                              "model": self.server.model_id, "choices": choices}
                if include_usage:
                    event_body["usage"] = None if not usage_marker else usage_marker
                data = json.dumps(event_body, ensure_ascii=False, separators=(",", ":"))
                with ka_lock:
                    try:
                        self.wfile.write(f"data: {data}\n\n".encode())
                        self.wfile.flush()
                        last_write[0] = time.time()
                    except OSError:
                        connected = False

            def _keepalive():
                ping = [{"index": 0, "delta": ({"reasoning_content": "."} if chat else {"content": ""}),
                         "logprobs": None, "finish_reason": None}]
                while not ka_stop.wait(1.0):
                    if not connected:
                        return
                    if time.time() - last_write[0] >= KA_GAP:
                        event(ping)

            if chat:
                event([{"index": 0, "delta": {"role": "assistant", "content": ""},
                        "logprobs": None, "finish_reason": None}])

            def emit(text):
                choice = ({"index": 0, "delta": {"content": text}, "logprobs": None,
                           "finish_reason": None} if chat else
                          {"index": 0, "text": text, "logprobs": None, "finish_reason": None})
                event([choice])

            ka_thread = threading.Thread(target=_keepalive, daemon=True)
            ka_thread.start()
            if chat:
                parser = StreamParser(
                    _tool_param_types(tools),
                    enable_tools=bool(tools),
                    initial_thinking=initial_thinking,
                )

                first_token_time = [None]
                first_content_time = [None]
                first_tool_time = [None]
                total_bytes = [0]
                backpressure_time = [0.0]

                def emit_chat_stream(chunk):
                    if dbg_echo:
                        sys.stderr.write(chunk); sys.stderr.flush()

                    observe_engine_data(chunk)

                    now = time.time()
                    if first_token_time[0] is None:
                        first_token_time[0] = now

                    deltas = parser.add_chunk(chunk)
                    for delta in deltas:
                        if "content" in delta and first_content_time[0] is None and delta["content"]:
                            first_content_time[0] = time.time()
                        if "tool_calls" in delta and first_tool_time[0] is None:
                            first_tool_time[0] = time.time()

                        choice = {"index": 0, "delta": delta, "logprobs": None, "finish_reason": None}
                        event_body = {"id": completion_id, "object": stream_object, "created": created,
                                      "model": self.server.model_id, "choices": [choice]}
                        data = json.dumps(event_body, ensure_ascii=False, separators=(",", ":"))
                        payload = f"data: {data}\n\n".encode()
                        total_bytes[0] += len(payload)

                        nonlocal connected
                        if not connected:
                            return

                        with ka_lock:
                            try:
                                t0 = time.time()
                                self.wfile.write(payload)
                                self.wfile.flush()
                                backpressure_time[0] += (time.time() - t0)
                                last_write[0] = time.time()
                            except OSError:
                                connected = False

                stats = self.server.engine.generate(
                    prompt, maximum, temperature, top_p, emit_chat_stream, cache_slot,
                    lambda: not connected, thinking_level=thinking_level)

                final_deltas = parser.finalize()
                for delta in final_deltas:
                    choice = {"index": 0, "delta": delta, "logprobs": None, "finish_reason": None}
                    event_body = {"id": completion_id, "object": stream_object, "created": created,
                                  "model": self.server.model_id, "choices": [choice]}
                    data = json.dumps(event_body, ensure_ascii=False, separators=(",", ":"))
                    payload = f"data: {data}\n\n".encode()
                    total_bytes[0] += len(payload)
                    if connected:
                        with ka_lock:
                            try:
                                t0 = time.time()
                                self.wfile.write(payload)
                                self.wfile.flush()
                                backpressure_time[0] += (time.time() - t0)
                                last_write[0] = time.time()
                            except OSError:
                                connected = False

                if dbg >= 1:
                    sys.stderr.write(f"\n[metrics] Stream: {total_bytes[0]} bytes, "
                                     f"TTFT: {(first_token_time[0] or time.time()) - created:.3f}s, "
                                     f"FirstContent: {(first_content_time[0] or time.time()) - created:.3f}s, "
                                     f"FirstTool: {(first_tool_time[0] or time.time()) - created:.3f}s, "
                                     f"Backpressure: {backpressure_time[0]:.3f}s\n")
                    sys.stderr.flush()

                finish = "tool_calls" if (tools and parser.tc_index > 0) else ("length" if stats["length_limited"] else "stop")
            else:
                def emit_plain(chunk):
                    if dbg_echo:
                        sys.stderr.write(chunk); sys.stderr.flush()
                    observe_engine_data(chunk)
                    emit(chunk)
                stats = self.server.engine.generate(
                    prompt, maximum, temperature, top_p, emit_plain, cache_slot,
                    lambda: not connected, thinking_level=thinking_level)
                finish = "length" if stats["length_limited"] else "stop"
            self.server.record_native_request(request_id, stats, generation_started, first_data_time[0])
            ka_stop.set()                          # generation done: stop the keepalive pump
            ka_thread.join(timeout=2)
            final_choice = ({"index": 0, "delta": {}, "logprobs": None, "finish_reason": finish}
                            if chat else {"index": 0, "text": "", "logprobs": None,
                                          "finish_reason": finish})
            event([final_choice])
            if include_usage:
                event([], self.usage(stats))
            if connected:
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    pass
            self.close_connection = True

    def client_disconnected(self):
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return False
            flags = socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)
            return self.connection.recv(1, flags) == b""
        except (OSError, ValueError):
            return True

    @staticmethod
    def usage(stats):
        prompt = stats["prompt_tokens"]
        completion = stats["completion_tokens"]
        cached = int(stats.get("prefix_reused_tokens", 0) or 0)
        result = {"prompt_tokens": prompt, "completion_tokens": completion,
                  "total_tokens": prompt + completion}
        if cached > 0:
            result["prompt_tokens_details"] = {"cached_tokens": cached}
        return result

    def chat_completion(self, body, request_id):
        req_thinking_level = _parse_request_thinking_level(body)
        reasoning_effort = body.get("reasoning_effort")
        if reasoning_effort in ("low", "minimal"):
            raise APIError(
                400,
                f"`reasoning_effort={reasoning_effort}` is disabled: use none, medium, high, or xhigh.",
                "reasoning_effort",
                "unsupported_value",
            )
        efforts = (None, "none", "medium", "high", "xhigh")
        if reasoning_effort not in efforts:
            raise APIError(400, "`reasoning_effort` must be none, medium, high, or xhigh.",
                           "reasoning_effort", "unsupported_value")
        if (reasoning_effort is None and "enable_thinking" not in body
                and req_thinking_level is None
                and os.environ.get("QWANTO_THINK", "0") == "1"):
            reasoning_effort = "high"
        if "enable_thinking" in body:
            enable_thinking = body.get("enable_thinking")
        elif reasoning_effort is not None:
            enable_thinking = reasoning_effort != "none"
        elif req_thinking_level == "none":
            enable_thinking = False
        else:
            enable_thinking = False
        if not isinstance(enable_thinking, bool):
            raise APIError(400, "`enable_thinking` must be a boolean.", "enable_thinking")
        tools = body.get("tools") or body.get("functions") or None
        # Autonomous Intelligence Augmentation (Skills routing & Memory RAG)
        messages = list(body.get("messages") or [])
        use_intelligence = body.get("intelligence", os.environ.get("QWANTO_INTELLIGENCE", "0") == "1")
        if use_intelligence and messages:
            last_user_msg = next((m.get("content") for m in reversed(messages) if m.get("role") == "user" and isinstance(m.get("content"), str)), None)
            if last_user_msg:
                try:
                    mem, skills, _, _ = _get_intelligence_subsystem()
                    augmented_context_parts = []
                    matched_skill = skills.route_skill(last_user_msg) if skills else None
                    if matched_skill:
                        augmented_context_parts.append(
                            f"[Skill: {matched_skill.name} (v{matched_skill.version})]\nInstructions: {matched_skill.instructions}"
                        )
                    if mem:
                        rag_items = mem.query(last_user_msg, tier="knowledge", limit=3)
                        if rag_items:
                            rag_text = "\n".join(f"- {item.content}" for item in rag_items)
                            augmented_context_parts.append(f"[Verified Knowledge Context]\n{rag_text}")
                        exp_items = mem.query(last_user_msg, tier="experience", limit=2)
                        if exp_items:
                            exp_text = "\n".join(f"- Lesson: {item.content}" for item in exp_items)
                            augmented_context_parts.append(f"[Past Lessons & Corrections]\n{exp_text}")
                    if augmented_context_parts:
                        system_prefix = "\n\n".join(augmented_context_parts)
                        has_system = False
                        new_messages = []
                        for msg in messages:
                            if msg.get("role") == "system" and not has_system:
                                new_messages.append({
                                    "role": "system",
                                    "content": f"{system_prefix}\n\n{msg.get('content', '')}".strip()
                                })
                                has_system = True
                            else:
                                new_messages.append(dict(msg))
                        if not has_system:
                            new_messages.insert(0, {
                                "role": "system",
                                "content": system_prefix
                            })
                        messages = new_messages
                except Exception:
                    pass
        prompt = render_chat(messages, enable_thinking, reasoning_effort, tools,
                             body.get("tool_choice"),
                             getattr(self.server, "chat_format", "glm"))
        self.generation(body, prompt, request_id, True)

    def completion(self, body, request_id):
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            raise APIError(400, "Qwanto currently requires `prompt` to be a string.", "prompt")
        if not prompt:
            raise APIError(400, "`prompt` must not be empty.", "prompt")
        self.generation(body, prompt, request_id, False)

    @staticmethod
    def _anthropic_to_openai_messages(body):
        raw_messages = body.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            raise APIError(400, "`messages` must be a non-empty list.", "messages")
        messages = []
        system = body.get("system")
        if isinstance(system, str) and system:
            messages.append({"role": "system", "content": system})
        elif isinstance(system, list):
            parts = [b.get("text", "") for b in system if isinstance(b, dict) and b.get("type") == "text"]
            joined = "\n".join(p for p in parts if p)
            if joined:
                messages.append({"role": "system", "content": joined})
        for msg in raw_messages:
            if not isinstance(msg, dict):
                raise APIError(400, "Each message must be an object.", "messages")
            role = msg.get("role")
            content = msg.get("content")
            if isinstance(content, str):
                messages.append({"role": role, "content": content})
                continue
            if not isinstance(content, list):
                messages.append({"role": role, "content": ""})
                continue
            text_parts = []
            tool_calls = []
            tool_results = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(str(block.get("text", "")))
                elif btype == "tool_use":
                    tool_calls.append({
                        "id": str(block.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {
                            "name": str(block.get("name") or ""),
                            "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                        },
                    })
                elif btype == "tool_result":
                    rc = block.get("content")
                    if isinstance(rc, list):
                        rc_text = "\n".join(str(x.get("text", "")) for x in rc if isinstance(x, dict))
                    else:
                        rc_text = "" if rc is None else str(rc)
                    tool_results.append({
                        "role": "tool",
                        "tool_call_id": str(block.get("tool_use_id") or ""),
                        "content": rc_text,
                    })
            if text_parts or tool_calls:
                entry = {"role": role, "content": "\n".join(text_parts)}
                if tool_calls:
                    entry["tool_calls"] = tool_calls
                messages.append(entry)
            messages.extend(tool_results)
        tools = None
        if isinstance(body.get("tools"), list) and body["tools"]:
            tools = []
            for t in body["tools"]:
                if isinstance(t, dict) and t.get("name"):
                    tools.append({
                        "type": "function",
                        "function": {
                            "name": t["name"],
                            "description": t.get("description", ""),
                            "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                        },
                    })
        tool_choice = body.get("tool_choice")
        oai_tool_choice = None
        if isinstance(tool_choice, dict):
            tc_type = tool_choice.get("type")
            if tc_type == "auto":
                oai_tool_choice = "auto"
            elif tc_type == "none":
                oai_tool_choice = "none"
            elif tc_type == "any":
                oai_tool_choice = "required"
            elif tc_type == "tool" and tool_choice.get("name"):
                oai_tool_choice = {"type": "function", "function": {"name": tool_choice["name"]}}
        return messages, tools, oai_tool_choice

    def messages_api(self, body, request_id):
        thinking_level = _parse_request_thinking_level(body)
        enable_thinking = thinking_level not in (None, "none")
        if "max_tokens" not in body:
            body = dict(body, max_tokens=self.server.max_tokens)
        if body.get("stop_sequences") is not None and body.get("stop") is None:
            raise APIError(400, "Custom stop sequences are not supported yet.", "stop_sequences", "unsupported_parameter")
        maximum, temperature, top_p = generation_options(body, self.server.max_tokens)
        messages, tools, tool_choice = self._anthropic_to_openai_messages(body)
        if tool_choice == "none":
            tools = None
        prompt = render_chat(messages, enable_thinking, thinking_level, tools,
                             tool_choice, getattr(self.server, "chat_format", "glm"))
        initial_thinking = prompt.endswith("<think>") or prompt.endswith("<think>\n")
        stream = bool(body.get("stream", False))
        msg_id = "msg_" + uuid.uuid4().hex[:24]
        model_name = self.server.model_id

        with self.server.scheduler.admit(self.client_disconnected, None) as admission:
            queue_wait, cache_slot = admission
            queue_headers = {"x-qwanto-queue-wait-ms": str(round(queue_wait * 1000))}
            generation_started = time.monotonic()
            first_data_time = [None]

            def observe(chunk):
                if chunk and first_data_time[0] is None:
                    first_data_time[0] = time.monotonic()

            if not stream:
                output = []
                stats = self.server.engine.generate(
                    prompt, maximum, temperature, top_p,
                    lambda c: (observe(c), output.append(c)),
                    cache_slot, self.client_disconnected, thinking_level=thinking_level,
                )
                self.server.record_native_request(request_id, stats, generation_started, first_data_time[0])
                text = "".join(output)
                content_str, reasoning, calls = parse_chat_output(
                    text, tools=tools, initial_thinking=initial_thinking,
                )
                blocks = []
                if reasoning:
                    blocks.append({"type": "thinking", "thinking": reasoning})
                if content_str or not calls:
                    blocks.append({"type": "text", "text": content_str})
                for call in calls:
                    fn = call.get("function") or {}
                    try:
                        parsed_input = json.loads(fn.get("arguments") or "{}")
                    except ValueError:
                        parsed_input = {}
                    blocks.append({
                        "type": "tool_use",
                        "id": call.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                        "name": fn.get("name") or "",
                        "input": parsed_input,
                    })
                cached = int(stats.get("prefix_reused_tokens", 0) or 0)
                stop_reason = "tool_use" if calls else ("max_tokens" if stats.get("length_limited") else "end_turn")
                payload = {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_name,
                    "content": blocks,
                    "stop_reason": stop_reason,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": max(0, int(stats.get("prompt_tokens", 0)) - cached),
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": cached,
                        "output_tokens": int(stats.get("completion_tokens", 0)),
                    },
                }
                self.send_json(200, payload, request_id, queue_headers)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
            self.send_header("x-request-id", request_id)
            for name, value in queue_headers.items():
                self.send_header(name, value)
            self.send_cors_headers()
            self.end_headers()
            connected = True

            def sse_event(name, data_obj):
                nonlocal connected
                if not connected:
                    return
                encoded = json.dumps(data_obj, ensure_ascii=False, separators=(",", ":"))
                try:
                    self.wfile.write(f"event: {name}\ndata: {encoded}\n\n".encode())
                    self.wfile.flush()
                except OSError:
                    connected = False

            sse_event("message_start", {
                "type": "message_start",
                "message": {
                    "id": msg_id, "type": "message", "role": "assistant", "model": model_name,
                    "content": [], "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            })
            parser = StreamParser(_tool_param_types(tools), enable_tools=bool(tools),
                                  initial_thinking=initial_thinking)
            active_block_type = [None]
            block_index = [-1]
            saw_tools = [False]

            def close_active_block():
                if active_block_type[0] is not None:
                    sse_event("content_block_stop", {"type": "content_block_stop", "index": block_index[0]})
                    active_block_type[0] = None

            def emit_delta_block(kind, text_val):
                if active_block_type[0] != kind:
                    close_active_block()
                    block_index[0] += 1
                    active_block_type[0] = kind
                    if kind == "thinking":
                        sse_event("content_block_start", {"type": "content_block_start", "index": block_index[0], "content_block": {"type": "thinking", "thinking": ""}})
                    else:
                        sse_event("content_block_start", {"type": "content_block_start", "index": block_index[0], "content_block": {"type": "text", "text": ""}})
                delta_obj = ({"type": "thinking_delta", "thinking": text_val}
                             if kind == "thinking" else {"type": "text_delta", "text": text_val})
                sse_event("content_block_delta", {"type": "content_block_delta", "index": block_index[0], "delta": delta_obj})

            def process_delta(delta):
                if delta.get("reasoning_content"):
                    emit_delta_block("thinking", delta["reasoning_content"])
                if delta.get("content"):
                    emit_delta_block("text", delta["content"])
                if delta.get("tool_calls"):
                    saw_tools[0] = True
                    for tc in delta["tool_calls"]:
                        close_active_block()
                        block_index[0] += 1
                        fn = tc.get("function") or {}
                        sse_event("content_block_start", {
                            "type": "content_block_start", "index": block_index[0],
                            "content_block": {"type": "tool_use", "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                                              "name": fn.get("name") or "", "input": {}},
                        })
                        if fn.get("arguments"):
                            sse_event("content_block_delta", {
                                "type": "content_block_delta", "index": block_index[0],
                                "delta": {"type": "input_json_delta", "partial_json": fn["arguments"]},
                            })
                        sse_event("content_block_stop", {"type": "content_block_stop", "index": block_index[0]})

            def handle_chunk(chunk):
                observe(chunk)
                for delta in parser.add_chunk(chunk):
                    process_delta(delta)

            stats = self.server.engine.generate(
                prompt, maximum, temperature, top_p, handle_chunk, cache_slot,
                lambda: not connected, thinking_level=thinking_level,
            )
            for delta in parser.finalize():
                process_delta(delta)
            close_active_block()
            self.server.record_native_request(request_id, stats, generation_started, first_data_time[0])
            cached = int(stats.get("prefix_reused_tokens", 0) or 0)
            stop_reason = "tool_use" if saw_tools[0] else ("max_tokens" if stats.get("length_limited") else "end_turn")
            sse_event("message_delta", {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {
                    "input_tokens": max(0, int(stats.get("prompt_tokens", 0)) - cached),
                    "cache_read_input_tokens": cached,
                    "output_tokens": int(stats.get("completion_tokens", 0)),
                },
            })
            sse_event("message_stop", {"type": "message_stop"})
            self.close_connection = True


def detect_chat_format(model_path):
    """Read the native container config and tokenizer markers; never infer from filename."""
    if not model_path or not str(model_path).lower().endswith(".qwn"):
        return "glm"
    try:
        import sys as _sys
        tools_dir = str(HERE / "tools")
        if tools_dir not in _sys.path:
            _sys.path.insert(0, tools_dir)
        from qwn_loader import QwnModel
        with QwnModel.open(model_path) as native:
            config = native.config if isinstance(native.config, dict) else {}
            arch = str(config.get("architecture") or "").lower()
            added_contents = set()
            tok_desc = next((t for t in native.tensors if t.name == "__qwn.tokenizer"), None)
            if tok_desc is not None:
                try:
                    tok_doc = json.loads(tok_desc.bytes().rstrip(b"\x00").decode("utf-8", "replace"))
                    for tok in (tok_doc.get("added_tokens") or []):
                        if isinstance(tok, dict) and isinstance(tok.get("content"), str):
                            added_contents.add(tok["content"])
                except Exception:
                    pass
            if int(config.get("is_qwen35", 0)) == 1 or arch == "qwen35":
                return "qwen35"
            if "granite" in arch or "<|start_of_role|>" in added_contents:
                return "granite"
            if "glm" in arch or "[gMASK]" in added_contents or "<sop>" in added_contents:
                return "glm"
            if "<|im_start|>" in added_contents or "qwen" in arch or "smollm" in arch or arch == "dense_llama_qwen_mistral":
                return "chatml"
    except Exception as error:
        print(f"[gateway] Could not detect chat template: {error}", file=sys.stderr)
    return "glm"


def serve(model, host="127.0.0.1", port=8000, model_id=None, api_key=None,
          cap=8, max_tokens=1024, engine=HERE / "glm", env=None, cors_origins=None,
          max_queue=8, queue_timeout=300, kv_slots=1, backend="auto", backend_url=None,
          ready_file=None):
    if not 1 <= max_tokens:
        raise ValueError("max_tokens must be positive")
    if not 0 <= port <= 65535:
        raise ValueError("port must be between 0 and 65535")
    if max_queue < 0:
        raise ValueError("max_queue cannot be negative")
    if queue_timeout <= 0:
        raise ValueError("queue_timeout must be positive")
    if not 1 <= kv_slots <= 16:
        raise ValueError("kv_slots must be between 1 and 16")
    if host not in ("127.0.0.1", "localhost", "::1") and not api_key:
        print("WARNING: API is listening beyond localhost without QWANTO_API_KEY", file=sys.stderr)

    # Restore last session settings only when caller did not specify --model
    settings = APIServer._load_settings()
    saved_path = settings.get("model_path", "")
    saved_ctx_size = settings.get("ctx_size", 16384)
    if not model and saved_path and os.path.exists(saved_path):
        model = saved_path
        model_exists = True
        print(f"Restored model from last session: {model} (ctx_size={saved_ctx_size})", file=sys.stderr)
        backend = "auto"
    else:
        model_exists = False
        if model:
            if os.path.exists(model):
                model_exists = True

    if backend is None:
        backend = "auto"
    if backend == "native":
        backend = "qwn"
    if backend not in ("auto", "qwn", "none", "llama-cpp", "llama.cpp"):
        raise ValueError("Qwanto Native gateway accepts only backend=auto, qwn, llama-cpp, or none.")

    if backend == "auto":
        gguf_entry, _ = orchestrator.resolve_gguf_entry(model) if (model and model_exists) else (None, [])
        if model and model_exists and model.lower().endswith(".qwn"):
            detected = "qwn"
        elif gguf_entry and _ensure_llama_server(allow_download=False):
            model = gguf_entry
            detected = "llama-cpp"
        else:
            detected = "none"
    else:
        detected = "llama-cpp" if backend == "llama.cpp" else backend
        if detected == "llama-cpp" and model and model_exists:
            gguf_entry, _ = orchestrator.resolve_gguf_entry(model)
            if gguf_entry:
                model = gguf_entry

    if detected == "qwn" and not model_exists:
        print(f"Warning: Model path '{model}' not found. Starting in standby mode with no active model.", file=sys.stderr)
        detected = "none"
    if model and model_exists and detected == "none":
        print("Model Required — add or convert a compatible model to Qwanto Native .qwn before starting inference.", file=sys.stderr)
        model = ""

    origins = DEFAULT_CORS_ORIGINS if cors_origins is None else tuple(cors_origins)
    server = APIServer((host, port), None, model_id, api_key, max_tokens, origins,
                       max_queue, queue_timeout, kv_slots)
    # Port 0 lets the OS allocate a free loopback port for packaged desktop
    # launches. Publish the bound address only after the listener exists.
    server.port = server.server_address[1]
    ready_payload = {
        "gateway": "qwanto",
        "api_version": GATEWAY_API_VERSION,
        "gateway_version": GATEWAY_VERSION,
        "host": host,
        "port": server.port,
        "url": f"http://{host}:{server.port}",
    }
    ready_line = "QWANTO_GATEWAY_READY " + json.dumps(ready_payload, separators=(",", ":"))
    print(ready_line, flush=True)
    if ready_file:
        ready_target = Path(ready_file).expanduser().resolve()
        ready_target.parent.mkdir(parents=True, exist_ok=True)
        ready_tmp = ready_target.with_name(ready_target.name + ".part")
        ready_tmp.write_text(json.dumps(ready_payload, indent=2) + "\n", encoding="utf-8")
        os.replace(ready_tmp, ready_target)
    server.backend = detected
    server.ctx_size = saved_ctx_size
    server.flash_attention = bool(settings.get("flash_attention", True))
    server.kv_cache_quant = str(settings.get("kv_cache_quant", "q4_0"))
    server.speculative_decoding = bool(settings.get("speculative_decoding", False))
    server.draft_model_path = str(settings.get("draft_model_path", "") or "")
    if server.draft_model_path:
        raise RuntimeError("qwnrun native MTP speculative decoding does not accept a separate draft model.")
    server.runtime_config = {
        "backend": str(settings.get(
            "runtime_backend", os.environ.get("QWANTO_RUNTIME_BACKEND", "auto"))),
        "context_size": int(server.ctx_size),
        "max_tokens": int(max_tokens),
        "speculative_decoding": server.speculative_decoding,
    }
    kv_mode = settings.get("runtime_kv_cache_mode")
    if kv_mode:
        server.runtime_config["kv_cache_mode"] = str(kv_mode)
    if settings.get("prefill_batch") is not None:
        server.runtime_config["prefill_batch"] = int(settings["prefill_batch"])
    
    server.engine_executable = engine
    server.env = env
    server.cap = cap
    server.model_path = model
    server.chat_format = detect_chat_format(model)
    if model:
        server.model_id = os.path.basename(model.rstrip("/\\")) or model
    
    runtime = None
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    server._loading = (detected != "none")
    http_thread = threading.Thread(target=server.serve_forever, daemon=True)
    http_thread.start()
    try:
        if detected == "none":
            server.active_backend = NoneBackend("none", server)
        elif detected == "qwn":
            executable = _qwn_executable(engine)
            if not Path(executable).exists():
                raise RuntimeError("qwnrun is not built; run: make -C c qwnrun")
            validation = verify_qwn_integrity(Path(model), record_on_first_pass=False)
            pool_env = dict(env or os.environ)
            if validation.get("sha256"):
                pool_env["QWANTO_VERIFY_SHA256"] = "1"
                pool_env["QWANTO_EXPECTED_SHA256"] = validation["sha256"]
            runtime = EnginePool(executable, model, cap, max_tokens, pool_env,
                                 kv_slots, server.runtime_config, server.ctx_size)
            server.engine = runtime
            server.active_backend = NativeBackend("native", server)
        elif detected == "llama-cpp":
            allow_dl = os.environ.get("QWANTO_ALLOW_EXTERNAL_RUNTIME") == "1"
            llama_exe = _ensure_llama_server(allow_download=allow_dl)
            if not llama_exe:
                raise RuntimeError("llama-server executable is required for GGUF serving")
            threads = _default_runtime_threads() or 8
            runtime, proxy_url = _spawn_llama_server(llama_exe, model, server.ctx_size, threads, server=server)
            server.proxy_url = proxy_url
            server.active_backend = backends.LlamaCppBackend("llama-cpp", proxy_url)

        server._loading = False
        server.runtime_proc = runtime
        server._save_settings()
        print(f"OpenAI-compatible API listening on http://{host}:{server.port}/v1", file=sys.stderr)
        signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
        while http_thread.is_alive():
            http_thread.join(timeout=0.5)
    finally:
        server._loading = False
        try:
            server.shutdown()
        except Exception:
            pass
        signal.signal(signal.SIGTERM, previous_sigterm)
        server.scheduler.close()
        server.server_close()
        if runtime is not None:
            if hasattr(runtime, "close"):
                runtime.close()
            elif hasattr(runtime, "terminate"):
                try:
                    runtime.terminate()
                    runtime.wait(timeout=5)
                except Exception:
                    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("QWANTO_MODEL"), required=False)
    parser.add_argument("--engine", default=str(HERE / "glm"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-id", default=os.environ.get("QWANTO_MODEL_ID"))
    parser.add_argument("--api-key", default=os.environ.get("QWANTO_API_KEY"))
    parser.add_argument("--cors-origin", action="append", default=None,
                        help="allowed browser origin; repeat as needed (use '*' for any origin)")
    parser.add_argument("--cap", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-queue", type=int, default=int(os.environ.get("QWANTO_MAX_QUEUE", "8")))
    parser.add_argument("--queue-timeout", type=float,
                        default=float(os.environ.get("QWANTO_QUEUE_TIMEOUT", "300")))
    parser.add_argument("--kv-slots", type=int, default=int(os.environ.get("QWANTO_KV_SLOTS", "1")))
    parser.add_argument("--backend", choices=("qwn", "native", "llama-cpp", "none", "auto"), default="auto",
                        help="Runtime selection (native .qwn via qwnrun or local .gguf via llama-server)")
    parser.add_argument("--ready-file", default=os.environ.get("QWANTO_READY_FILE"),
                        help="Write the structured readiness payload to this path")
    parser.add_argument("--enable-web-search", action="store_true",
                        help="Allow consent-gated web search from the Web Studio console")
    args = parser.parse_args()
    if args.enable_web_search:
        os.environ["QWANTO_ENABLE_WEB_SEARCH"] = "1"
    
    serve(args.model, args.host, args.port, args.model_id, args.api_key,
          args.cap,args.max_tokens,args.engine,cors_origins=args.cors_origin,
          max_queue=args.max_queue,queue_timeout=args.queue_timeout,kv_slots=args.kv_slots,
           backend=args.backend, ready_file=args.ready_file)


if __name__ == "__main__":
    main()
