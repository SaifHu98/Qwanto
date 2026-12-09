#!/usr/bin/env python3
"""Qwanto Resource Orchestrator — built from scratch, dependency-free.

Profiles the machine (GPU VRAM, RAM, CPU, disk), reads the GGUF model
structure directly from the file header, and computes the optimal split of
the model across GPU + RAM + CPU + NVMe so llama.cpp's optimized kernels are
driven at maximum useful speed:

  - how many layers go to VRAM (-ngl), the rest stay in RAM/mmap (NVMe)
  - multi-GPU proportional tensor split (-ts)
  - batch/ubatch sizing depending on full vs partial offload
  - KV-cache memory accounting (with quantization factors)
  - thread count from physical cores and the user's CPU limit

The hot path stays inside llama.cpp's hand-tuned CUDA/Vulkan/SIMD kernels;
this module is the control plane that decides *where* every byte lives.
"""

from __future__ import annotations

import os
import re
import struct
import subprocess
import sys

_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def resolve_gguf_entry(path) -> tuple[str | None, list[str]]:
    """Resolve a single .gguf, split-shard .gguf family, or directory of shards.

    Returns ``(entry_shard_path, all_shard_paths)`` or ``(None, [])`` when no
    valid GGUF payload is found. Passing ``entry_shard_path`` to ``llama-server``
    lets llama.cpp automatically mmap sibling ``-NNNNN-of-MMMMM.gguf`` shards.
    """
    if not path:
        return None, []
    p = str(path)
    if os.path.isfile(p):
        if not p.lower().endswith(".gguf"):
            return None, []
        parent = os.path.dirname(os.path.abspath(p))
        base = os.path.basename(p)
        m = _SHARD_RE.match(base)
        if m:
            prefix, total = m.group(1), m.group(3)
            pat = re.compile(rf"^{re.escape(prefix)}-(\d{{5}})-of-{re.escape(total)}\.gguf$", re.IGNORECASE)
            shards = sorted(
                (os.path.join(parent, f) for f in os.listdir(parent) if pat.match(f)),
                key=lambda s: pat.match(os.path.basename(s)).group(1),
            )
            if shards:
                return shards[0], shards
        return os.path.abspath(p), [os.path.abspath(p)]
    if os.path.isdir(p):
        ggufs = sorted(
            os.path.join(p, f)
            for f in os.listdir(p)
            if f.lower().endswith(".gguf") and os.path.isfile(os.path.join(p, f))
        )
        primary = [g for g in ggufs if "mmproj" not in os.path.basename(g).lower()]
        cands = primary or ggufs
        if not cands:
            return None, []
        for c in cands:
            if _SHARD_RE.match(os.path.basename(c)):
                return resolve_gguf_entry(c)
        return os.path.abspath(cands[0]), [os.path.abspath(cands[0])]
    return None, []

# ---------------------------------------------------------------- GGUF parsing

_GGUF_MAGIC = b"GGUF"

# value-type -> fixed byte size (None = variable)
_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_T_STRING, _T_ARRAY = 8, 9

_SCALAR_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
               6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}


def _read_str(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def _read_scalar(f, vtype):
    size = _SCALAR_SIZES[vtype]
    (val,) = struct.unpack(_SCALAR_FMT[vtype], f.read(size))
    return bool(val) if vtype == 7 else val


def _skip_value(f, vtype):
    if vtype in _SCALAR_SIZES:
        f.seek(_SCALAR_SIZES[vtype], 1)
    elif vtype == _T_STRING:
        (n,) = struct.unpack("<Q", f.read(8))
        f.seek(n, 1)
    elif vtype == _T_ARRAY:
        (etype,) = struct.unpack("<I", f.read(4))
        (count,) = struct.unpack("<Q", f.read(8))
        if etype in _SCALAR_SIZES:
            f.seek(_SCALAR_SIZES[etype] * count, 1)
        elif etype == _T_STRING:
            for _ in range(count):
                (n,) = struct.unpack("<Q", f.read(8))
                f.seek(n, 1)
        else:
            raise ValueError(f"nested arrays unsupported (etype={etype})")
    else:
        raise ValueError(f"unknown GGUF value type {vtype}")


_GGML_BLOCKS = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (256, 56), 28: (1, 2), 29: (1, 2), 30: (1, 2),
}


def _scan_gguf_tensors(f, n_tensors: int) -> dict:
    """Scan GGUF tensor descriptors (names, shapes, dtypes — zero weight reads)."""
    ple_table_bytes = 0
    routed_moe_bytes = 0
    active_core_bytes = 0
    for _ in range(n_tensors):
        name = _read_str(f)
        (nd,) = struct.unpack("<I", f.read(4))
        dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
        ttype, _ = struct.unpack("<IQ", f.read(12))
        numel = 1
        for d in dims:
            numel *= d
        bs, bsz = _GGML_BLOCKS.get(ttype, (1, 2))
        nbytes = ((numel + bs - 1) // bs) * bsz
        if "per_layer_token_embd" in name:
            ple_table_bytes += nbytes
        elif "_exps." in name or ".ffn_gate." in name or ".ffn_up." in name or ".ffn_down." in name:
            routed_moe_bytes += nbytes
        else:
            active_core_bytes += nbytes
    return {
        "ple_table_bytes": ple_table_bytes,
        "routed_moe_bytes": routed_moe_bytes,
        "active_core_bytes": active_core_bytes,
    }


def parse_gguf_meta(path: str) -> dict:
    """Read architecture metadata (and tensor tier breakdown) from a GGUF header or split shard dir."""
    entry, shards = resolve_gguf_entry(path)
    if not entry:
        if os.path.isfile(path):
            entry, shards = path, [path]
        else:
            raise ValueError(f"not a GGUF file or directory: {path}")
    file_bytes = sum(os.path.getsize(s) for s in shards)
    wanted_suffixes = ("block_count", "embedding_length",
                       "attention.head_count", "attention.head_count_kv",
                       "attention.key_length", "attention.value_length",
                       "context_length", "expert_count", "expert_used_count",
                       "full_attention_interval",
                       "embedding_length_per_layer_input")
    out = {"arch": "", "file_bytes": file_bytes, "shard_count": len(shards), "entry_path": entry}
    found = {}
    with open(entry, "rb") as f:
        if f.read(4) != _GGUF_MAGIC:
            raise ValueError("not a GGUF file")
        (version,) = struct.unpack("<I", f.read(4))
        if version < 2:
            raise ValueError(f"GGUF v{version} unsupported")
        (n_tensors,) = struct.unpack("<Q", f.read(8))
        (n_kv,) = struct.unpack("<Q", f.read(8))
        for _ in range(n_kv):
            key = _read_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            if n_tensors == 0 and out["arch"] and all(
                    k in found for k in ("block_count", "embedding_length",
                                         "head_count", "head_count_kv")):
                break
            interesting = (key == "general.architecture" or
                           any(key.endswith("." + s) for s in wanted_suffixes))
            if interesting and vtype != _T_ARRAY:
                val = (_read_str(f) if vtype == _T_STRING
                       else _read_scalar(f, vtype))
                if key == "general.architecture":
                    out["arch"] = str(val)
                elif key.endswith(".attention.head_count_kv"):
                    found["head_count_kv"] = val
                elif key.endswith(".attention.head_count"):
                    found["head_count"] = val
                elif key.endswith(".attention.key_length"):
                    found["key_length"] = val
                elif key.endswith(".attention.value_length"):
                    found["value_length"] = val
                else:
                    found[key.rsplit(".", 1)[-1]] = val
            else:
                _skip_value(f, vtype)
        if n_tensors > 0:
            out.update(_scan_gguf_tensors(f, n_tensors))
    if len(shards) > 1:
        ple = int(out.get("ple_table_bytes") or 0)
        moe = int(out.get("routed_moe_bytes") or 0)
        core = int(out.get("active_core_bytes") or 0)
        for sp in shards[1:]:
            try:
                with open(sp, "rb") as sf:
                    if sf.read(4) != _GGUF_MAGIC:
                        continue
                    (sv,) = struct.unpack("<I", sf.read(4))
                    if sv < 2:
                        continue
                    (snt,) = struct.unpack("<Q", sf.read(8))
                    (snkv,) = struct.unpack("<Q", sf.read(8))
                    for _ in range(snkv):
                        _read_str(sf)
                        (vt,) = struct.unpack("<I", sf.read(4))
                        _skip_value(sf, vt)
                    if snt > 0:
                        t = _scan_gguf_tensors(sf, snt)
                        ple += int(t.get("ple_table_bytes") or 0)
                        moe += int(t.get("routed_moe_bytes") or 0)
                        core += int(t.get("active_core_bytes") or 0)
            except Exception:
                continue
        out["ple_table_bytes"] = ple
        out["routed_moe_bytes"] = moe
        out["active_core_bytes"] = core
    out["n_layers"] = int(found.get("block_count", 0)) or None
    out["n_embd"] = int(found.get("embedding_length", 0)) or None
    out["n_head"] = int(found.get("head_count", 0)) or None
    out["n_head_kv"] = int(found.get("head_count_kv", found.get("head_count", 0))) or None
    out["key_length"] = int(found.get("key_length", 0)) or None
    out["value_length"] = int(found.get("value_length", 0)) or None
    out["ctx_train"] = int(found.get("context_length", 0)) or None
    out["expert_count"] = int(found.get("expert_count", 0))
    out["expert_used_count"] = int(found.get("expert_used_count", 0))
    out["full_attn_interval"] = int(found.get("full_attention_interval", 0))
    out["ple_dim"] = int(found.get("embedding_length_per_layer_input", 0))
    if not out["n_layers"]:
        raise ValueError("GGUF metadata missing block_count")
    return out


# ------------------------------------------------------------ hardware profile

def _ram_bytes() -> tuple[int, int]:
    """(total, available) RAM in bytes."""
    if sys.platform == "win32":
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return int(st.ullTotalPhys), int(st.ullAvailPhys)
    try:
        with open("/proc/meminfo") as fh:
            info = fh.read()
        import re
        total = int(re.search(r"MemTotal:\s+(\d+)", info).group(1)) * 1024
        avail = int(re.search(r"MemAvailable:\s+(\d+)", info).group(1)) * 1024
        return total, avail
    except Exception:
        return 0, 0


def _gpus() -> list[dict]:
    """[{name, total_bytes, free_bytes}] — NVIDIA via nvidia-smi; else empty."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        gpus = []
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                gpus.append({"name": parts[0],
                             "total_bytes": int(float(parts[1])) * 1024 * 1024,
                             "free_bytes": int(float(parts[2])) * 1024 * 1024})
        return gpus
    except Exception:
        return []


def _physical_cores() -> int:
    try:
        from resource_plan import physical_cpu_count
        return physical_cpu_count()
    except Exception:
        n = os.cpu_count() or 4
        return max(1, n // 2)


def profile_hardware() -> dict:
    total, avail = _ram_bytes()
    return {"ram_total": total, "ram_available": avail,
            "gpus": _gpus(), "physical_cores": _physical_cores()}


# ---------------------------------------------------------------- the planner

# bytes per element for KV cache types (per-element average incl. block scales)
_KV_BPE = {"f16": 2.0, "q8_0": 1.0625, "q5_1": 0.75, "q5_0": 0.6875,
           "q4_1": 0.625, "q4_0": 0.5625}

_VRAM_SAFETY = 0.92          # usable fraction of reported free VRAM
_COMPUTE_OVERHEAD = 900 << 20  # graph/compute buffers reserve per GPU (bytes)


def kv_cache_bytes(meta: dict, ctx: int, kv_quant: str = "f16") -> int:
    """Total KV cache size for `ctx` tokens across attention layers."""
    n_layers = meta["n_layers"]
    n_embd = meta.get("n_embd") or 2048
    n_head = meta.get("n_head") or 16
    n_head_kv = meta.get("n_head_kv") or n_head
    head_dim = meta.get("key_length") or (n_embd // max(1, n_head))
    interval = int(meta.get("full_attn_interval") or 0)
    kv_layers = max(1, n_layers // interval) if interval > 1 else n_layers
    bpe = _KV_BPE.get(kv_quant, 2.0)
    return int(2 * ctx * n_head_kv * head_dim * kv_layers * bpe)


def plan(model_path: str, ctx_size: int = 16384, kv_cache_quant: str = "q4_0",
         cpu_limit: int = 100, hw: dict | None = None,
         meta: dict | None = None) -> dict:
    """Compute the optimal GPU/RAM/CPU/NVMe split for a GGUF model.

    hw/meta can be injected for testing; otherwise measured live.
    """
    meta = meta or parse_gguf_meta(model_path)
    hw = hw or profile_hardware()
    notes: list[str] = []

    n_layers = meta["n_layers"]
    model_bytes = meta["file_bytes"]
    ple_bytes = int(meta.get("ple_table_bytes") or 0)
    moe_bytes = int(meta.get("routed_moe_bytes") or 0)
    core_bytes = int(meta.get("active_core_bytes") or 0)
    is_tiered_moe = moe_bytes > 0 and core_bytes > 0
    kv_total = kv_cache_bytes(meta, ctx_size, kv_cache_quant)

    gpus = hw.get("gpus") or []
    vram_free = sum(g["free_bytes"] for g in gpus)
    vram_total = sum(g.get("total_bytes") or g["free_bytes"] for g in gpus)

    override_tensors: list[tuple[str, str]] = []
    n_cpu_moe: int | None = None
    lazy_mode: str | None = "on" if ple_bytes > 0 else None
    if ple_bytes > 0:
        notes.append(f"PLE lookup table ({ple_bytes / 1e9:.2f} GB) streamed on-demand via host mmap (--lazy-mode on)")

    if not gpus:
        # Unknown GPU (AMD/Intel via Vulkan or none): let llama.cpp decide.
        ngl = 999
        notes.append("GPU VRAM unknown (no nvidia-smi) — delegating layer "
                     "placement to llama.cpp (-ngl 999)")
    elif is_tiered_moe:
        # Leave 14% / >=1.2 GiB VRAM margin on WDDM/CUDA to avoid slow shared-memory spills.
        reserve = max(_COMPUTE_OVERHEAD, int(vram_total * 0.14)) * len(gpus)
        usable = max(0.0, vram_free - reserve)
        moe_per_layer = moe_bytes / max(1, n_layers)
        if core_bytes + kv_total <= usable:
            ngl = 999
            rem_vram = usable - core_bytes - kv_total
            gpu_moe_layers = min(n_layers, max(0, int(rem_vram / moe_per_layer))) if moe_per_layer > 0 else n_layers
            n_cpu_moe = max(0, n_layers - gpu_moe_layers)
            notes.append(
                f"MoE tiered offload: all {n_layers} core/attn/GDN layers on GPU "
                f"({core_bytes / 1e9:.2f} GB), {gpu_moe_layers}/{n_layers} MoE expert layers "
                f"in VRAM, {n_cpu_moe} in host RAM/mmap (-ncmoe {n_cpu_moe})"
            )
        else:
            n_cpu_moe = n_layers
            layer_cost = (core_bytes / (n_layers + 1)) + (kv_total / n_layers)
            ngl = min(n_layers + 1, max(0, int(usable / layer_cost))) if layer_cost > 0 else 0
            notes.append(f"MoE constrained VRAM: {ngl}/{n_layers} core layers on GPU, all experts on CPU")
    else:
        layer_bytes = model_bytes / (n_layers + 1)
        kv_per_layer = kv_total / n_layers
        usable = vram_free * _VRAM_SAFETY - _COMPUTE_OVERHEAD * len(gpus)
        per_layer_cost = layer_bytes + kv_per_layer
        fit = int(usable / per_layer_cost) if per_layer_cost > 0 else 0
        if fit >= n_layers + 1:
            ngl = 999
            notes.append(f"model + KV fit fully in VRAM "
                         f"({model_bytes / 1e9:.1f} GB model, "
                         f"{kv_total / 1e9:.2f} GB KV) — full GPU offload")
        else:
            ngl = max(0, fit)
            notes.append(f"partial offload: {ngl}/{n_layers} layers to GPU, "
                         f"rest served from RAM/NVMe via mmap")

    # multi-GPU proportional split by free VRAM
    tensor_split = None
    if len(gpus) > 1 and vram_free > 0:
        ratios = [g["free_bytes"] / vram_free for g in gpus]
        tensor_split = ",".join(f"{r:.2f}" for r in ratios)
        notes.append(f"tensor split across {len(gpus)} GPUs: {tensor_split}")

    full_offload = ngl == 999
    batch, ubatch = (2048, 512) if full_offload else (512, 512)

    threads = max(1, int(hw.get("physical_cores", 4) * max(1, min(100, cpu_limit)) / 100))

    # RAM sanity: if the CPU-resident part exceeds available RAM, NVMe mmap
    # streaming kicks in — inform, don't block.
    if gpus and (not full_offload or (n_cpu_moe and n_cpu_moe > 0)):
        if is_tiered_moe:
            cpu_part = ple_bytes + (n_cpu_moe or 0) * (moe_bytes / max(1, n_layers))
        else:
            cpu_part = model_bytes - ngl * (model_bytes / (n_layers + 1))
        if cpu_part > hw.get("ram_available", 0) > 0:
            notes.append("CPU-resident weights exceed free RAM — NVMe mmap "
                         "streaming will be used (slower, but runs)")

    return {"ngl": ngl, "tensor_split": tensor_split, "batch": batch,
            "ubatch": ubatch, "threads": threads, "n_layers": n_layers,
            "model_bytes": model_bytes, "kv_cache_bytes": kv_total,
            "vram_free_bytes": vram_free, "full_offload": full_offload,
            "n_cpu_moe": n_cpu_moe, "lazy_mode": lazy_mode,
            "override_tensors": override_tensors,
            "ple_table_bytes": ple_bytes, "routed_moe_bytes": moe_bytes,
            "active_core_bytes": core_bytes,
            "notes": notes}


def describe(p: dict) -> str:
    gb = 1 << 30
    extra = ""
    if p.get("n_cpu_moe") is not None:
        extra += f" ncmoe={p['n_cpu_moe']}"
    if p.get("lazy_mode"):
        extra += f" lazy={p['lazy_mode']}"
    lines = [f"model {p['model_bytes'] / gb:.2f} GB · {p['n_layers']} layers · "
             f"KV {p['kv_cache_bytes'] / gb:.2f} GB",
             f"plan: ngl={p['ngl']} batch={p['batch']} ubatch={p['ubatch']} "
             f"threads={p['threads']}{extra}"
             + (f" tensor-split={p['tensor_split']}" if p["tensor_split"] else "")]
    lines += p["notes"]
    return "\n".join(lines)
