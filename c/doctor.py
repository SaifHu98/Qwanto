#!/usr/bin/env python3
"""Read-only installation diagnostics for qwanto."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from resource_plan import GB, build_plan, discover_gpus, format_plan, memory_available


def _inspect_qwn_container(model: Path, c_dir: Path):
    """Inspect a .qwn file and its integrity status without touching weights or CUDA."""
    tools_dir = str(c_dir / "tools")
    for path in (str(c_dir), tools_dir):
        if path not in sys.path:
            sys.path.insert(0, path)
    from qwn_convert import inspect_qwn
    from model_acquisition import AcquisitionError, verify_qwn_integrity

    meta = inspect_qwn(str(model))
    integrity = {"verified": False, "source": None, "error": None}
    try:
        res = verify_qwn_integrity(model)
        integrity = {"verified": bool(res.get("integrity_verified")), "source": res.get("verification_source"), "sha256": res.get("sha256"), "error": None}
    except AcquisitionError as exc:
        integrity["error"] = str(exc)
    return meta, integrity


def _check(identifier, status, summary, **details):
    item = {"id": identifier, "status": status, "summary": summary}
    if details:
        item["details"] = details
    return item


def cuda_linkage(engine_path):
    """Return CUDA linkage state without loading the executable or CUDA runtime."""
    if not Path(engine_path).is_file() or os.name != "posix":
        return {"linked": False, "missing": False}
    try:
        result = subprocess.run(["ldd", str(engine_path)], capture_output=True, text=True,
                                timeout=3, check=False)
    except (OSError, subprocess.SubprocessError):
        return {"linked": False, "missing": False}
    lines = [line for line in result.stdout.splitlines() if "libcudart" in line]
    return {"linked": any("not found" not in line for line in lines),
            "missing": any("not found" in line for line in lines)}


def run_doctor(model, ram_gb=0, context=4096, gpu_indices=None, vram_gb=0, *,
               engine_path, available_memory=None, available_disk=None, gpus=None,
               linkage=None):
    """Collect a complete report. No model payload, engine, or CUDA context is loaded."""
    model = Path(model).expanduser().resolve()
    engine = Path(engine_path)
    checks = []
    plan = None

    available_memory = memory_available() if available_memory is None else available_memory
    detected_gpus = discover_gpus() if gpus is None else list(gpus)
    if linkage is None:
        linkage = cuda_linkage(engine)
        if sys.platform == "win32" and not linkage.get("linked") and (engine.parent / "qwn_cuda.dll").is_file():
            linkage = {"linked": True, "missing": False}
    selected_gpus = detected_gpus
    if gpu_indices is not None:
        wanted = set(gpu_indices)
        selected_gpus = [gpu for gpu in detected_gpus if gpu["index"] in wanted]

    is_qwn_target = model.suffix.lower() == ".qwn" and not model.is_dir()
    if is_qwn_target:
        if model.is_file() and os.access(model, os.R_OK):
            checks.append(_check("model.path", "pass", "model container is readable", path=str(model)))
            try:
                qwn_meta, qwn_integrity = _inspect_qwn_container(model, Path(__file__).resolve().parent)
                tensor_names = {t.get("name") for t in (qwn_meta.get("tensors") or [])}
                has_cfg = "__qwn.config" in tensor_names
                has_tok = "__qwn.tokenizer" in tensor_names
                checks.append(_check("model.config", "pass" if has_cfg else "warn",
                                     "embedded __qwn.config present" if has_cfg else "embedded __qwn.config not present"))
                checks.append(_check("model.tokenizer", "pass" if has_tok else "warn",
                                     "embedded __qwn.tokenizer present" if has_tok else "embedded __qwn.tokenizer not present"))
                if qwn_integrity.get("verified"):
                    checks.append(_check("model.integrity", "pass", "SHA-256 integrity verified",
                                         source=qwn_integrity.get("source"), sha256=qwn_integrity.get("sha256")))
                else:
                    checks.append(_check("model.integrity", "fail", qwn_integrity.get("error") or "SHA-256 verification failed"))
                model_bytes = model.stat().st_size
                checks.append(_check("model.shards", "pass", "valid QWN container",
                                     tensors=qwn_meta.get("n_tensors", len(tensor_names)), model_bytes=model_bytes))
                free_disk = available_disk if available_disk is not None else shutil.disk_usage(model.parent).free
                disk_status = "warn" if free_disk < GB else "pass"
                checks.append(_check("storage.disk", disk_status,
                                     "less than 1 GB is free on backing store" if disk_status == "warn" else "model backing store is available",
                                     available_bytes=free_disk, model_bytes=model_bytes))
                ram_ok = bool(available_memory) and (ram_gb * GB <= available_memory if ram_gb else True)
                ram_status = "pass" if ram_ok else ("warn" if not available_memory else "fail")
                ram_summary = "host RAM fits container metadata" if ram_status == "pass" else (
                    "available RAM could not be measured" if ram_status == "warn" else "planned RAM budget exceeds available memory"
                )
                checks.append(_check("memory.ram", ram_status, ram_summary,
                                     available_bytes=available_memory, model_bytes=model_bytes))
            except Exception as exc:
                checks.append(_check("model.shards", "fail", f"invalid .qwn container: {exc}"))
                checks.append(_check("storage.disk", "skip", "storage check requires a valid model"))
                checks.append(_check("memory.ram", "skip", "RAM check requires a valid model"))
        else:
            checks.append(_check("model.path", "fail", "model file does not exist or is unreadable", path=str(model)))
            checks.append(_check("model.shards", "fail", "model file missing"))
            checks.append(_check("storage.disk", "skip", "storage check requires a valid model"))
            checks.append(_check("memory.ram", "skip", "RAM check requires a valid model"))

        # Check engine binary + CUDA for .qwn path identically
        if sys.platform == "win32":
            engine_ok = engine.is_file()
        else:
            engine_ok = engine.is_file() and os.access(engine, os.X_OK)
        if engine_ok:
            checks.append(_check("engine.binary", "pass", "engine executable is ready", path=str(engine)))
        elif engine.is_file():
            checks.append(_check("engine.binary", "fail", "engine exists but is not executable", path=str(engine)))
        else:
            checks.append(_check("engine.binary", "fail", "engine is not built", path=str(engine)))

        if gpu_indices == []:
            checks.append(_check("accelerator.cuda", "skip", "GPU use was explicitly disabled"))
        elif gpu_indices is not None and len(selected_gpus) != len(set(gpu_indices)):
            checks.append(_check("accelerator.cuda", "fail", "one or more requested GPUs were not detected",
                                 requested=gpu_indices, detected=[gpu["index"] for gpu in detected_gpus]))
        elif selected_gpus and linkage.get("missing"):
            checks.append(_check("accelerator.cuda", "fail", "CUDA runtime library is missing"))
        elif selected_gpus and linkage.get("linked"):
            checks.append(_check("accelerator.cuda", "pass", "CUDA engine and devices are available",
                                 devices=[gpu["index"] for gpu in selected_gpus]))
        elif selected_gpus:
            checks.append(_check("accelerator.cuda", "warn", "NVIDIA GPU detected without CUDA DLL; CPU path is available",
                                 devices=[gpu["index"] for gpu in selected_gpus]))
        else:
            checks.append(_check("accelerator.cuda", "skip", "no NVIDIA GPU detected; CPU path is available"))

        api_key_set = bool(os.environ.get("QWANTO_API_KEY"))
        checks.append(_check("security.isolation", "pass",
                             "API key protection enabled" if api_key_set else "unauthenticated local access (set QWANTO_API_KEY for authorization)",
                             api_key_configured=api_key_set, path_traversal_guarded=True))
        statuses = {item["status"] for item in checks}
        status = "error" if "fail" in statuses else "warning" if "warn" in statuses else "ok"
        return {"schema_version": 1, "status": status, "model": str(model), "checks": checks, "plan": None}

    if model.is_dir() and os.access(model, os.R_OK):
        checks.append(_check("model.path", "pass", "model directory is readable", path=str(model)))
    elif model.is_dir():
        checks.append(_check("model.path", "fail", "model directory is not readable", path=str(model)))
    else:
        checks.append(_check("model.path", "fail", "model directory does not exist", path=str(model)))

    config = model / "config.json"
    try:
        valid_config = isinstance(json.loads(config.read_text(encoding="utf-8")), dict)
    except (OSError, ValueError):
        valid_config = False
    checks.append(_check("model.config", "pass" if valid_config else "fail",
                         "config.json is valid" if valid_config else "config.json is missing or invalid"))
    tokenizer = model / "tokenizer.json"
    checks.append(_check("model.tokenizer", "pass" if tokenizer.is_file() else "fail",
                         "tokenizer.json found" if tokenizer.is_file() else "tokenizer.json is missing"))
    if model.is_dir() and os.access(model, os.W_OK):
        checks.append(_check("storage.persistence", "pass", "model directory can store usage and KV state"))
    elif model.is_dir():
        checks.append(_check("storage.persistence", "warn", "model directory is read-only; disable persistence or change permissions"))
    else:
        checks.append(_check("storage.persistence", "skip", "persistence requires a model directory"))

    engine = Path(engine_path)
    # On Windows, os.access(X_OK) always returns True for any existing file
    # (NTFS has no execute bit; executability is governed by file extension).
    # So a chmod(0o644) "non-executable" scenario can't be detected via X_OK
    # on Windows. Use a platform-aware check: on POSIX, honor the mode bits;
    # on Windows, any existing file is treated as executable. (#141)
    if sys.platform == "win32":
        engine_ok = engine.is_file()
    else:
        engine_ok = engine.is_file() and os.access(engine, os.X_OK)
    if engine_ok:
        checks.append(_check("engine.binary", "pass", "engine executable is ready", path=str(engine)))
    elif engine.is_file():
        checks.append(_check("engine.binary", "fail", "engine exists but is not executable", path=str(engine)))
    else:
        checks.append(_check("engine.binary", "fail", "engine is not built", path=str(engine)))

    selected_gpus = detected_gpus
    if gpu_indices is not None:
        wanted = set(gpu_indices)
        selected_gpus = [gpu for gpu in detected_gpus if gpu["index"] in wanted]

    if gpu_indices == []:
        checks.append(_check("accelerator.cuda", "skip", "GPU use was explicitly disabled"))
    elif gpu_indices is not None and len(selected_gpus) != len(set(gpu_indices)):
        checks.append(_check("accelerator.cuda", "fail", "one or more requested GPUs were not detected",
                             requested=gpu_indices, detected=[gpu["index"] for gpu in detected_gpus]))
    elif selected_gpus and linkage.get("missing"):
        checks.append(_check("accelerator.cuda", "fail", "CUDA runtime library is missing"))
    elif selected_gpus and linkage.get("linked"):
        checks.append(_check("accelerator.cuda", "pass", "CUDA engine and devices are available",
                             devices=[gpu["index"] for gpu in selected_gpus]))
    elif selected_gpus:
        checks.append(_check("accelerator.cuda", "warn", "NVIDIA GPU detected but the engine is CPU-only",
                             devices=[gpu["index"] for gpu in selected_gpus]))
    else:
        checks.append(_check("accelerator.cuda", "skip", "no NVIDIA GPU detected; CPU path is available"))

    try:
        plan = build_plan(model, ram_gb, context, gpu_indices, vram_gb,
                          available_memory=available_memory, available_disk=available_disk,
                          gpus=detected_gpus)
        model_info = plan["model"]
        checks.append(_check("model.shards", "pass", "safetensors headers are valid",
                             shards=model_info["shards"], model_bytes=model_info["model_bytes"]))
        disk = plan["tiers"]["disk"]
        disk_status = "warn" if disk["available_bytes"] < GB else "pass"
        disk_summary = ("less than 1 GB is free for runtime state" if disk_status == "warn" else
                        "model backing store is available")
        checks.append(_check("storage.disk", disk_status, disk_summary,
                             available_bytes=disk["available_bytes"], model_bytes=disk["model_bytes"]))
        ram = plan["tiers"]["ram"]
        if not available_memory:
            ram_status, ram_summary = "warn", "available RAM could not be measured"
        elif ram["budget_bytes"] > available_memory:
            ram_status, ram_summary = "fail", "planned RAM budget exceeds available memory"
        elif ram["cache_slots_per_layer"] < 1:
            ram_status, ram_summary = "fail", "RAM budget cannot hold one expert slot per sparse layer"
        else:
            ram_status, ram_summary = "pass", "RAM budget is viable"
        checks.append(_check("memory.ram", ram_status, ram_summary,
                             available_bytes=available_memory, budget_bytes=ram["budget_bytes"],
                             cache_slots_per_layer=ram["cache_slots_per_layer"]))
        if plan["warnings"]:
            checks.append(_check("placement.plan", "warn", "; ".join(plan["warnings"])))
        else:
            checks.append(_check("placement.plan", "pass", "tier placement has no warnings"))
    except (OSError, ValueError, KeyError) as error:
        checks.append(_check("model.shards", "fail", str(error)))
        checks.append(_check("storage.disk", "skip", "storage check requires a valid model"))
        checks.append(_check("memory.ram", "skip", "RAM projection requires a valid model"))
        checks.append(_check("placement.plan", "skip", "placement requires a valid model"))

    api_key_set = bool(os.environ.get("QWANTO_API_KEY"))
    sec_summary = "API key protection enabled" if api_key_set else "unauthenticated local access (set QWANTO_API_KEY for authorization)"
    sec_status = "pass"
    checks.append(_check("security.isolation", sec_status, sec_summary, api_key_configured=api_key_set, path_traversal_guarded=True))

    statuses = {item["status"] for item in checks}
    status = "error" if "fail" in statuses else "warning" if "warn" in statuses else "ok"
    return {"schema_version": 1, "status": status, "model": str(model),
            "checks": checks, "plan": plan}


def format_doctor(report):
    icons = {"pass": "ok", "warn": "warn", "fail": "fail", "skip": "skip"}
    lines = [f"qwanto doctor · {report['model']}"]
    for check in report["checks"]:
        lines.append(f"[{icons[check['status']]:>4}] {check['id']:<18} {check['summary']}")
    if report["plan"]:
        lines.extend(["", format_plan(report["plan"])])
    lines.extend(["", f"result {report['status']}"])
    return "\n".join(lines)


def probe_host_rates(engine_path, timeout_seconds=8):
    """Run read-only `--probe --json` against qwnrun to measure live DRAM bandwidth."""
    engine = Path(engine_path)
    if not engine.is_file():
        return {"status": "unavailable", "reason": "engine binary missing"}
    try:
        res = subprocess.run(
            [str(engine), "--probe", "--json"],
            capture_output=True, text=True, timeout=timeout_seconds, check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return json.loads(res.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {"status": "error", "reason": str(exc)}
    return {"status": "unavailable", "reason": "probe exited non-zero"}


def exit_code(report):
    return 1 if report["status"] == "error" else 0
