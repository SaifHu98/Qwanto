"""Local-first model acquisition, verification, and conversion helpers.

This module intentionally uses only the Python standard library.  Network
access is performed only after a caller has built an explicit provider
manifest; CI tests use an explicitly enabled loopback HTTP server.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_LIBRARY = PROJECT_ROOT / "models"
DEFAULT_MAX_BYTES = 128 * 1024 * 1024 * 1024
MIN_FREE_BYTES = 64 * 1024 * 1024
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
SUPPORTED_SOURCE_FORMATS = {"gguf", "safetensors", "pytorch"}
UNSUPPORTED_SOURCE_EXTENSIONS = {".onnx": "ONNX", ".h5": "Keras/H5", ".keras": "Keras"}
GIB = 1024 ** 3


class AcquisitionError(ValueError):
    """A user-actionable acquisition or validation failure."""


def _hidden_process_kwargs() -> dict:
    """Keep the internal qwnrun smoke process out of the Windows desktop UI."""
    if os.name != "nt":
        return {}
    return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}


def _native_smoke_timeout(size_bytes: int) -> int:
    """Allow cold mmap/open time to scale with model size without hanging forever."""
    return min(120, max(10, 10 + ((max(0, int(size_bytes)) + GIB - 1) // GIB) * 3))


@dataclass(frozen=True)
class ProviderManifest:
    provider: str
    artifact_id: str
    filename: str
    url: str
    format: str
    expected_size: Optional[int] = None
    sha256: Optional[str] = None
    gated: bool = False
    license_url: Optional[str] = None
    license_confirmed: bool = False
    verification: str = "unverified"

    def to_dict(self) -> dict:
        return asdict(self)


# Official, metadata-only model choices exposed by the local UI.  The URLs are
# resolved only after the user explicitly starts a download.  HF does not
# publish checksums in the model-card directory listing, so these artifacts
# remain honestly marked as unverified until a checksum is supplied.
OFFICIAL_MODEL_PRESETS = {
    "qwen38-flash-next-ud-q4-k-xl": {
        "id": "qwen38-flash-next-ud-q4-k-xl",
        "name": "Qwen3.8-Flash-Next · UD-Q4_K_XL",
        "role": "official_agent",
        "provider": "huggingface",
        "repository": "unsloth/Qwen3.8-Flash-Next-GGUF",
        "revision": "main",
        "subfolder": "UD-Q4_K_XL",
        "files": [
            "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
            "Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf",
            "Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf",
            "Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf",
        ],
        "size_display": "~111 GB · 4 GGUF shards",
        "architecture": "Gated DeltaNet + QSA + MoE + MTP",
        "runtime_state": "external_source_only",
        "source_url": "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-Q4_K_XL",
    },
    "qwen38-27b-q4-k-m": {
        "id": "qwen38-27b-q4-k-m",
        "name": "Qwen3.8-27B · Q4_K_M",
        "role": "lightweight_fallback",
        "provider": "huggingface",
        "repository": "ggml-org/Qwen3.8-27B-GGUF",
        "revision": "main",
        "subfolder": "",
        "files": ["Qwen3.8-27B-Q4_K_M.gguf"],
        "size_display": "~19 GB · single GGUF",
        "architecture": "Qwen3.8-27B",
        "runtime_state": "external_source_only",
        "source_url": "https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/tree/main",
    },
}


def model_preset_catalog() -> list[dict]:
    """Return official preset metadata without network access or side effects."""
    return [
        {
            key: value
            for key, value in preset.items()
            if key != "files"
        } | {"files": list(preset["files"])}
        for preset in OFFICIAL_MODEL_PRESETS.values()
    ]


def model_preset_manifests(preset_id: str) -> tuple[dict, list[ProviderManifest]]:
    """Build a validated manifest list for one official preset."""
    try:
        preset = OFFICIAL_MODEL_PRESETS[preset_id]
    except KeyError as exc:
        raise AcquisitionError(f"Unknown official model preset: {preset_id}") from exc
    manifests = [
        HuggingFaceProvider.manifest(
            preset["repository"],
            "/".join(part for part in (preset["subfolder"], filename) if part),
            revision=preset["revision"],
        )
        for filename in preset["files"]
    ]
    return preset, manifests


def _safe_filename(filename: str) -> str:
    decoded = urllib.parse.unquote(filename).replace("\\", "/")
    name = Path(decoded).name
    if not name or name in {".", ".."} or "/" in decoded:
        raise AcquisitionError("The model filename must be a single safe path component.")
    if any(ord(char) < 32 for char in name) or name.startswith("."):
        raise AcquisitionError("The model filename contains a forbidden character.")
    return name


def _format_for_path(filename: str, *, directory: bool = False) -> str:
    lower = filename.lower()
    if directory or lower.endswith(".safetensors"):
        return "safetensors"
    if lower.endswith(".gguf"):
        return "gguf"
    if lower.endswith((".pt", ".pth", ".bin")):
        return "pytorch"
    for suffix, label in UNSUPPORTED_SOURCE_EXTENSIONS.items():
        if lower.endswith(suffix):
            raise AcquisitionError(f"{label} input is unsupported; no verified QWN reader is implemented.")
    raise AcquisitionError("Unsupported model format. Supported sources are GGUF, Safetensors, and PyTorch checkpoints.")


def detect_source_format(path: Path | str) -> str:
    source = Path(path)
    if source.is_dir():
        if not any(source.glob("*.safetensors")):
            raise AcquisitionError("A model directory must contain at least one .safetensors shard.")
        return "safetensors"
    if not source.is_file():
        raise AcquisitionError(f"Model source does not exist: {source}")
    try:
        with source.open("rb") as stream:
            magic = stream.read(4)
    except OSError as exc:
        raise AcquisitionError(f"Cannot inspect model source: {exc}") from exc
    if magic == b"GGUF":
        return "gguf"
    return _format_for_path(source.name)


def _host_allowed(host: str, allowed_hosts: set[str]) -> bool:
    host = host.lower().rstrip(".")
    return any(host == allowed or host.endswith("." + allowed) for allowed in allowed_hosts)


def validate_download_url(
    url: str,
    *,
    allowed_hosts: set[str],
    allow_localhost_http: bool = False,
) -> urllib.parse.SplitResult:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"https", "http"} or not parsed.hostname:
        raise AcquisitionError("Model downloads require an HTTPS URL.")
    if parsed.username or parsed.password or parsed.fragment:
        raise AcquisitionError("Model URLs must not contain credentials or fragments.")
    host = parsed.hostname.lower().rstrip(".")
    if parsed.scheme == "http":
        if not (allow_localhost_http and host in LOOPBACK_HOSTS):
            raise AcquisitionError("Plain HTTP is allowed only for an explicitly enabled loopback test server.")
    if not _host_allowed(host, allowed_hosts):
        raise AcquisitionError(f"Download host is not allowlisted: {host}")
    return parsed


class HuggingFaceProvider:
    HOSTS = {"huggingface.co"}

    @staticmethod
    def manifest(
        repository: str,
        filename: str,
        *,
        revision: str = "main",
        expected_size: Optional[int] = None,
        sha256: Optional[str] = None,
        gated: bool = False,
        license_url: Optional[str] = None,
        license_confirmed: bool = False,
    ) -> ProviderManifest:
        if "/" not in repository or any(part in {"", ".", ".."} for part in repository.split("/")):
            raise AcquisitionError("Hugging Face repository must be an owner/name pair.")
        if not revision or "/" in revision or ".." in revision:
            raise AcquisitionError("Hugging Face revision must be a single safe identifier.")
        decoded_filename = urllib.parse.unquote(filename).replace("\\", "/")
        if any(part in {"", ".", ".."} for part in decoded_filename.split("/")):
            raise AcquisitionError("Hugging Face filename contains an unsafe path component.")
        safe_name = _safe_filename(Path(decoded_filename).name)
        if gated and not license_confirmed:
            raise AcquisitionError("The gated model license must be explicitly confirmed before download.")
        url = "https://huggingface.co/{}/resolve/{}/{}".format(
            repository,
            urllib.parse.quote(revision, safe=""),
            urllib.parse.quote(filename.replace("\\", "/"), safe="/"),
        )
        return ProviderManifest(
            provider="huggingface",
            artifact_id=f"{repository}@{revision}:{filename}",
            filename=safe_name,
            url=url,
            format=_format_for_path(filename),
            expected_size=expected_size,
            sha256=sha256.lower() if sha256 else None,
            gated=gated,
            license_url=license_url,
            license_confirmed=license_confirmed,
            verification="verified" if sha256 else "unverified",
        )


class DirectHttpsProvider:
    @staticmethod
    def manifest(
        url: str,
        filename: Optional[str] = None,
        *,
        allowed_hosts: Optional[set[str]] = None,
        allow_localhost_http: bool = False,
        expected_size: Optional[int] = None,
        sha256: Optional[str] = None,
    ) -> ProviderManifest:
        parsed = urllib.parse.urlsplit(url)
        hosts = {h.lower().rstrip(".") for h in (allowed_hosts or set())}
        if not hosts:
            raise AcquisitionError("A direct URL requires an explicit approved host allowlist.")
        validate_download_url(url, allowed_hosts=hosts, allow_localhost_http=allow_localhost_http)
        chosen = _safe_filename(filename or Path(parsed.path).name)
        return ProviderManifest(
            provider="direct_https",
            artifact_id=url,
            filename=chosen,
            url=url,
            format=_format_for_path(chosen),
            expected_size=expected_size,
            sha256=sha256.lower() if sha256 else None,
            verification="verified" if sha256 else "unverified",
        )


class LocalFileProvider:
    @staticmethod
    def manifest(path: Path | str, *, expected_sha256: Optional[str] = None) -> ProviderManifest:
        source = Path(path)
        if not source.is_file():
            raise AcquisitionError(f"Local model file does not exist: {source}")
        return ProviderManifest(
            provider="local_file",
            artifact_id=str(source.resolve()),
            filename=_safe_filename(source.name),
            url="",
            format=detect_source_format(source),
            expected_size=source.stat().st_size,
            sha256=expected_sha256.lower() if expected_sha256 else None,
            verification="verified" if expected_sha256 else "unverified",
        )


def provider_catalog() -> list[dict]:
    """Return metadata only; this function performs no network access."""
    return [
        {
            "id": "huggingface",
            "name": "Hugging Face public artifacts",
            "network": True,
            "requires_https": True,
            "requires_license_confirmation_for_gated": True,
            "formats": ["gguf", "safetensors", "pytorch"],
        },
        {
            "id": "direct_https",
            "name": "Direct HTTPS",
            "network": True,
            "requires_https": True,
            "formats": ["gguf", "safetensors", "pytorch"],
        },
        {
            "id": "local_file",
            "name": "Local file import",
            "network": False,
            "requires_https": False,
            "formats": ["gguf", "safetensors", "pytorch"],
        },
    ]


def sha256_file(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _within(root: Path, target: Path) -> bool:
    try:
        target.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def destination_for(root: Path | str, filename: str) -> Path:
    library = Path(root).resolve()
    name = _safe_filename(filename)
    library.mkdir(parents=True, exist_ok=True)
    destination = (library / name).resolve()
    if not _within(library, destination):
        raise AcquisitionError("Model destination escapes the model library.")
    return destination


class SafeDownloadManager:
    def __init__(self, model_library: Path | str = DEFAULT_MODEL_LIBRARY, *, max_bytes: int = DEFAULT_MAX_BYTES):
        self.model_library = Path(model_library).resolve()
        self.max_bytes = max_bytes
        self.lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.pause_event = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.connections = 1
        self.speed_limit = 0
        self._status = self._initial_status()

    @staticmethod
    def _initial_status() -> dict:
        return {
            "status": "idle", "filename": "", "dest_path": "", "url": "",
            "provider": "", "downloaded": 0, "total": 0, "speed": 0.0,
            "speed_bytes_per_sec": 0.0, "progress": 0.0, "eta_seconds": None,
            "error": None, "verification": "unverified", "sha256": None,
            "partial_path": "", "retry_count": 0, "max_bytes": DEFAULT_MAX_BYTES,
            "connections": 1, "speed_limit": 0, "chunks_done": 0, "chunks_total": 0,
        }

    def _update(self, **values) -> None:
        with self.lock:
            self._status.update(values)

    def get_status(self) -> dict:
        with self.lock:
            return dict(self._status)

    def start_download(self, manifest: ProviderManifest, destination: Optional[Path | str] = None, *, overwrite: bool = False, allow_localhost_http: bool = False) -> None:
        with self.lock:
            if self._status["status"] in {"downloading", "paused"}:
                raise AcquisitionError("A download is already in progress.")
        target = destination_for(self.model_library, manifest.filename) if destination is None else Path(destination).resolve()
        if not _within(self.model_library, target):
            raise AcquisitionError("Download destination must remain inside the model library.")
        if target.exists() and not overwrite:
            raise AcquisitionError(f"Refusing to overwrite existing model: {target.name}")
        if manifest.expected_size is not None and (manifest.expected_size < 0 or manifest.expected_size > self.max_bytes):
            raise AcquisitionError("The model exceeds the configured maximum download size.")
        if manifest.provider != "local_file":
            hosts = {urllib.parse.urlsplit(manifest.url).hostname.lower()}
            validate_download_url(manifest.url, allowed_hosts=hosts, allow_localhost_http=allow_localhost_http)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.cancel_event.clear()
        self.pause_event.clear()
        partial = target.with_name(target.name + ".part")
        self._update(
            status="downloading", filename=manifest.filename, dest_path=str(target),
            partial_path=str(partial), url=manifest.url, provider=manifest.provider,
            downloaded=partial.stat().st_size if partial.exists() else 0,
            total=manifest.expected_size or 0, speed=0.0, speed_bytes_per_sec=0.0,
            progress=0.0, eta_seconds=None, error=None,
            verification=manifest.verification, sha256=manifest.sha256, retry_count=0,
            max_bytes=self.max_bytes, connections=self.connections, speed_limit=self.speed_limit,
        )
        self.thread = threading.Thread(
            target=self._run,
            args=(manifest, target, partial, allow_localhost_http, overwrite),
            daemon=True,
        )
        self.thread.start()

    def pause(self) -> None:
        with self.lock:
            if self._status["status"] == "downloading":
                self.pause_event.set()
                self._status["status"] = "paused"

    def resume(self) -> None:
        with self.lock:
            if self._status["status"] == "paused":
                self.pause_event.clear()
                self._status["status"] = "downloading"

    def cancel(self) -> None:
        with self.lock:
            if self._status["status"] in {"downloading", "paused"}:
                self.cancel_event.set()
                self.pause_event.clear()

    def set_connections(self, count: int) -> None:
        self.connections = max(1, min(32, int(count)))
        self._update(connections=self.connections)

    def set_speed_limit(self, bytes_per_second: int) -> None:
        self.speed_limit = max(0, int(bytes_per_second))
        self._update(speed_limit=self.speed_limit)

    def _check_disk(self, path: Path, required: int) -> None:
        usage = shutil.disk_usage(path.parent)
        if usage.free < required + MIN_FREE_BYTES:
            raise AcquisitionError(
                f"Insufficient free disk space: {usage.free} bytes available, {required + MIN_FREE_BYTES} required."
            )

    def _open_response(self, manifest: ProviderManifest, offset: int, allow_localhost_http: bool):
        if manifest.provider == "local_file":
            return None
        hosts = {urllib.parse.urlsplit(manifest.url).hostname.lower()}
        validate_download_url(manifest.url, allowed_hosts=hosts, allow_localhost_http=allow_localhost_http)
        headers = {"User-Agent": "Qwanto/0.1", "Accept": "application/octet-stream"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        response = urllib.request.urlopen(urllib.request.Request(manifest.url, headers=headers), timeout=60)
        final_url = response.geturl()
        final_hosts = {urllib.parse.urlsplit(manifest.url).hostname.lower()}
        validate_download_url(final_url, allowed_hosts=final_hosts, allow_localhost_http=allow_localhost_http)
        return response

    def _run(
        self,
        manifest: ProviderManifest,
        target: Path,
        partial: Path,
        allow_localhost_http: bool,
        overwrite: bool,
    ) -> None:
        try:
            if manifest.provider == "local_file":
                self._import_local(manifest, target, partial)
            else:
                self._download_remote(manifest, target, partial, allow_localhost_http)
            digest = sha256_file(partial)
            if manifest.sha256 and digest.lower() != manifest.sha256.lower():
                raise AcquisitionError(f"SHA-256 mismatch: expected {manifest.sha256}, got {digest}")
            if manifest.expected_size is not None and partial.stat().st_size != manifest.expected_size:
                raise AcquisitionError(f"Downloaded size mismatch: expected {manifest.expected_size}, got {partial.stat().st_size}")
            if target.exists() and not overwrite:
                raise AcquisitionError(f"Refusing to overwrite existing model: {target.name}")
            os.replace(partial, target)
            size = target.stat().st_size
            self._update(status="completed", downloaded=size, total=size, progress=100.0,
                         eta_seconds=0.0, verification="verified" if manifest.sha256 else "unverified",
                         sha256=digest, partial_path="", error=None)
        except Exception as exc:
            cancelled = self.cancel_event.is_set()
            if cancelled:
                try:
                    partial.unlink()
                except FileNotFoundError:
                    pass
            elif "SHA-256 mismatch" in str(exc):
                partial.unlink(missing_ok=True)
            self._update(status="error", error="Download cancelled by user" if cancelled else str(exc),
                         partial_path="" if cancelled or "SHA-256 mismatch" in str(exc) else str(partial))

    def _import_local(self, manifest: ProviderManifest, target: Path, partial: Path) -> None:
        source = Path(urllib.parse.urlparse(manifest.artifact_id).path if manifest.artifact_id.startswith("file:") else manifest.artifact_id)
        source = source.resolve()
        if not source.is_file():
            raise AcquisitionError(f"Local model file does not exist: {source}")
        size = source.stat().st_size
        if size > self.max_bytes:
            raise AcquisitionError("The local model exceeds the configured maximum size.")
        self._check_disk(target, size)
        shutil.copyfile(source, partial)

    def _download_remote(self, manifest: ProviderManifest, target: Path, partial: Path, allow_localhost_http: bool) -> None:
        offset = partial.stat().st_size if partial.exists() else 0
        started = time.monotonic()
        for attempt in range(4):
            if self.cancel_event.is_set():
                raise AcquisitionError("Download cancelled by user")
            try:
                response = self._open_response(manifest, offset, allow_localhost_http=allow_localhost_http)
                if response is None:
                    raise AcquisitionError("Remote provider did not return a response.")
                status = getattr(response, "status", response.getcode())
                accepts_range = status == 206 and offset > 0
                if offset and not accepts_range:
                    response.close()
                    offset = 0
                    partial.unlink(missing_ok=True)
                    response = self._open_response(manifest, 0, allow_localhost_http=allow_localhost_http)
                    status = getattr(response, "status", response.getcode())
                content_length = int(response.headers.get("Content-Length") or 0)
                total = manifest.expected_size or (offset + content_length if accepts_range else content_length)
                if total > self.max_bytes:
                    raise AcquisitionError("The remote model exceeds the configured maximum size.")
                self._check_disk(target, max(0, total - offset))
                mode = "ab" if accepts_range else "wb"
                if not accepts_range:
                    offset = 0
                with response, partial.open(mode) as output:
                    downloaded = offset
                    self._update(total=total, downloaded=downloaded)
                    while True:
                        if self.cancel_event.is_set():
                            raise AcquisitionError("Download cancelled by user")
                        while self.pause_event.is_set():
                            if self.cancel_event.wait(0.2):
                                raise AcquisitionError("Download cancelled by user")
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        downloaded += len(chunk)
                        if downloaded > self.max_bytes:
                            raise AcquisitionError("The remote model exceeded the configured maximum size.")
                        output.write(chunk)
                        elapsed = max(0.001, time.monotonic() - started)
                        speed = downloaded / elapsed
                        if self.speed_limit:
                            target_elapsed = downloaded / self.speed_limit
                            if target_elapsed > elapsed:
                                time.sleep(target_elapsed - elapsed)
                                elapsed = max(0.001, time.monotonic() - started)
                                speed = downloaded / elapsed
                        eta = (total - downloaded) / speed if total and speed > 0 else None
                        self._update(downloaded=downloaded, total=total,
                                    progress=(downloaded / total * 100.0) if total else 0.0,
                                    speed=speed / (1024 * 1024), speed_bytes_per_sec=speed,
                                    eta_seconds=eta)
                return
            except Exception:
                if attempt >= 3 or self.cancel_event.is_set():
                    raise
                self._update(retry_count=attempt + 1)
                offset = partial.stat().st_size if partial.exists() else 0
                time.sleep(0.2 * (attempt + 1))

    def start_bundle(
        self,
        preset_id: str,
        manifests: list[ProviderManifest],
        *,
        destination: Optional[Path | str] = None,
        metadata: Optional[dict] = None,
        overwrite: bool = False,
        allow_localhost_http: bool = False,
    ) -> None:
        """Download a multi-file model atomically per shard.

        Completed shards are never replaced implicitly.  A small manifest is
        written after each successful shard so an interrupted bundle can be
        resumed without redownloading completed files.
        """
        if not manifests:
            raise AcquisitionError("The model preset contains no files.")
        with self.lock:
            if self._status["status"] in {"downloading", "paused"}:
                raise AcquisitionError("A download is already in progress.")
        bundle_name = _safe_filename(preset_id)
        bundle_dir = self.model_library / bundle_name if destination is None else Path(destination).resolve()
        if not _within(self.model_library, bundle_dir):
            raise AcquisitionError("Bundle destination must remain inside the model library.")
        if bundle_dir.exists() and not bundle_dir.is_dir():
            raise AcquisitionError(f"Bundle destination is not a directory: {bundle_dir}")
        bundle_dir.mkdir(parents=True, exist_ok=True)
        for manifest in manifests:
            if manifest.expected_size is not None and (
                manifest.expected_size < 0 or manifest.expected_size > self.max_bytes
            ):
                raise AcquisitionError("A bundle artifact exceeds the configured maximum download size.")
            if manifest.provider != "local_file":
                host = urllib.parse.urlsplit(manifest.url).hostname
                if not host:
                    raise AcquisitionError("Bundle artifact has no download host.")
                validate_download_url(
                    manifest.url,
                    allowed_hosts={host},
                    allow_localhost_http=allow_localhost_http,
                )
        marker = bundle_dir / ".qwanto-bundle.json"
        previous = {}
        if marker.exists():
            try:
                previous = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, TypeError, json.JSONDecodeError) as exc:
                raise AcquisitionError(f"Existing bundle manifest is invalid: {exc}") from exc
            if previous.get("preset_id") != preset_id:
                raise AcquisitionError("The destination already belongs to a different model preset.")
        completed = set(previous.get("completed_files", []))
        marker_data = {
            "schema_version": 1,
            "preset_id": preset_id,
            "runtime_state": "external_source_only",
            "verification": "unverified",
            "metadata": metadata or {},
            "files": [manifest.to_dict() for manifest in manifests],
            "completed_files": sorted(completed),
        }
        self._write_bundle_marker(marker, marker_data)
        self.cancel_event.clear()
        self.pause_event.clear()
        self._update(
            status="downloading", filename=preset_id, dest_path=str(bundle_dir),
            partial_path="", url="", provider="huggingface", downloaded=0, total=0,
            progress=0.0, speed=0.0, speed_bytes_per_sec=0.0, eta_seconds=None,
            error=None, verification="unverified", sha256=None, retry_count=0,
            bundle_id=preset_id, current_file="", files_done=len(completed),
            files_total=len(manifests), bundle_mode=True,
        )
        self.thread = threading.Thread(
            target=self._run_bundle,
            args=(preset_id, manifests, bundle_dir, marker, marker_data, completed, overwrite, allow_localhost_http),
            daemon=True,
        )
        self.thread.start()

    @staticmethod
    def _write_bundle_marker(marker: Path, data: dict) -> None:
        temporary = marker.with_name(marker.name + ".part")
        temporary.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, marker)

    def _run_bundle(
        self,
        preset_id: str,
        manifests: list[ProviderManifest],
        bundle_dir: Path,
        marker: Path,
        marker_data: dict,
        completed: set[str],
        overwrite: bool,
        allow_localhost_http: bool,
    ) -> None:
        try:
            for index, manifest in enumerate(manifests):
                target = bundle_dir / manifest.filename
                partial = target.with_name(target.name + ".part")
                if manifest.filename in completed:
                    if not target.is_file():
                        completed.remove(manifest.filename)
                    else:
                        continue
                if target.exists() and not overwrite:
                    raise AcquisitionError(
                        f"Refusing to overwrite existing bundle artifact: {target.name}"
                    )
                self._update(
                    filename=f"{preset_id}: {manifest.filename}", current_file=manifest.filename,
                    files_done=len(completed), files_total=len(manifests),
                    partial_path=str(partial), progress=0.0, downloaded=partial.stat().st_size if partial.exists() else 0,
                    total=manifest.expected_size or 0, verification=manifest.verification,
                    sha256=manifest.sha256, retry_count=0,
                )
                if manifest.provider == "local_file":
                    self._import_local(manifest, target, partial)
                else:
                    self._download_remote(manifest, target, partial, allow_localhost_http)
                digest = sha256_file(partial)
                if manifest.sha256 and digest.lower() != manifest.sha256.lower():
                    raise AcquisitionError(f"SHA-256 mismatch: expected {manifest.sha256}, got {digest}")
                if manifest.expected_size is not None and partial.stat().st_size != manifest.expected_size:
                    raise AcquisitionError(
                        f"Downloaded size mismatch: expected {manifest.expected_size}, got {partial.stat().st_size}"
                    )
                if target.exists() and not overwrite:
                    raise AcquisitionError(f"Refusing to overwrite existing bundle artifact: {target.name}")
                os.replace(partial, target)
                completed.add(manifest.filename)
                marker_data["completed_files"] = sorted(completed)
                self._write_bundle_marker(marker, marker_data)
                self._update(files_done=len(completed), current_file=manifest.filename)
            self._update(
                status="completed", filename=preset_id, current_file="", files_done=len(manifests),
                files_total=len(manifests), progress=100.0, downloaded=0, total=0,
                partial_path="", eta_seconds=0.0, error=None, verification="unverified",
            )
        except Exception as exc:
            cancelled = self.cancel_event.is_set()
            current = self.get_status().get("partial_path")
            if cancelled and current:
                Path(current).unlink(missing_ok=True)
            self._update(
                status="error",
                error="Download cancelled by user" if cancelled else str(exc),
                partial_path="" if cancelled else self.get_status().get("partial_path", ""),
            )


def _is_hex_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdefABCDEF" for ch in value)
    )


def verified_registry_path() -> Path:
    override = os.environ.get("QWANTO_VERIFIED_MODELS_FILE", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    root_env = os.environ.get("QWANTO_MODEL_ROOT", "").strip()
    if root_env:
        return Path(root_env).expanduser().resolve().parent / "verified-models.json"
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return (base / "Qwanto" / "verified-models.json").resolve()
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / "Qwanto" / "verified-models.json").resolve()
    base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    return (base / "qwanto" / "verified-models.json").resolve()


def _load_verified_registry() -> dict:
    if os.environ.get("QWANTO_DISABLE_SETTINGS") == "1" and not os.environ.get("QWANTO_VERIFIED_MODELS_FILE"):
        return {}
    reg = verified_registry_path()
    if not reg.is_file():
        return {}
    try:
        data = json.loads(reg.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as exc:
        raise AcquisitionError(f"Verified model registry is unreadable or corrupted: {exc}") from exc


def record_verified_qwn(path: Path | str, sha256_hex: str, size_bytes: int) -> None:
    if os.environ.get("QWANTO_DISABLE_SETTINGS") == "1" and not os.environ.get("QWANTO_VERIFIED_MODELS_FILE"):
        return
    if not _is_hex_sha256(sha256_hex):
        raise AcquisitionError("Cannot record invalid SHA-256 digest.")
    target = Path(path).resolve()
    reg = verified_registry_path()
    try:
        data = _load_verified_registry()
    except AcquisitionError:
        data = {}
    data[str(target)] = {
        "sha256": sha256_hex.lower(),
        "size_bytes": int(size_bytes),
        "verified_at_unix": int(time.time()),
    }
    reg.parent.mkdir(parents=True, exist_ok=True)
    tmp = reg.with_name(reg.name + ".part")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, reg)


def resolve_expected_qwn_sha256(path: Path | str) -> tuple[Optional[str], Optional[str]]:
    target = Path(path).resolve()
    repo_root = Path(__file__).resolve().parent.parent
    repo_pin: Optional[str] = None
    repo_source: Optional[str] = None

    repo_manifest = repo_root / "docs" / "model-manifest.json"
    if repo_manifest.is_file():
        try:
            doc = json.loads(repo_manifest.read_text(encoding="utf-8"))
            for entry in doc.get("models") or []:
                rel = entry.get("target_file")
                sha = entry.get("target_sha256")
                if isinstance(rel, str) and (repo_root / rel).resolve() == target:
                    if entry.get("blocked") is True or str(entry.get("status", "")).upper() == "BLOCKED":
                        reason = entry.get("blocked_reason") or "integrity or provenance blocked"
                        raise AcquisitionError(
                            f"Model {target.name} is BLOCKED in repository manifest: {reason}"
                        )
                    if _is_hex_sha256(sha):
                        repo_pin = sha.lower()
                        repo_source = "repo_manifest"
        except (OSError, json.JSONDecodeError) as exc:
            raise AcquisitionError(f"Corrupted repository model manifest: {exc}") from exc

    cert_manifest = repo_root / "experiments" / "certification" / "certified_models.json"
    if cert_manifest.is_file():
        try:
            cert_doc = json.loads(cert_manifest.read_text(encoding="utf-8"))
            for entry in cert_doc.get("models") or []:
                rel = entry.get("artifact")
                sha = entry.get("sha256")
                if isinstance(rel, str) and (repo_root / rel).resolve() == target:
                    if entry.get("blocked") is True or str(entry.get("status", "")).upper() == "BLOCKED":
                        reason = entry.get("blocked_reason") or "integrity or provenance blocked"
                        raise AcquisitionError(
                            f"Model {target.name} is BLOCKED in certified manifest: {reason}"
                        )
                    if _is_hex_sha256(sha):
                        cert_sha = sha.lower()
                        if repo_pin and repo_pin != cert_sha:
                            raise AcquisitionError(
                                f"Repository manifests disagree on SHA-256 for {target.name}: "
                                f"{repo_pin} != {cert_sha}."
                            )
                        repo_pin = cert_sha
                        repo_source = repo_source or "certified_manifest"
        except (OSError, json.JSONDecodeError) as exc:
            raise AcquisitionError(f"Corrupted certified model manifest: {exc}") from exc

    sidecar_pin: Optional[str] = None
    sidecar = target.with_name(target.name + ".manifest.json")
    if sidecar.exists():
        try:
            manifest = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AcquisitionError(f"Corrupted sidecar manifest {sidecar.name}: {exc}") from exc
        if not isinstance(manifest, dict):
            raise AcquisitionError(f"Invalid sidecar manifest structure in {sidecar.name}.")
        expected = manifest.get("output_sha256") or manifest.get("sha256")
        if not _is_hex_sha256(expected):
            raise AcquisitionError(f"Sidecar manifest {sidecar.name} is missing a valid SHA-256 digest.")
        sidecar_pin = expected.lower()
        if repo_pin and sidecar_pin != repo_pin:
            raise AcquisitionError(
                f"Sidecar manifest SHA-256 disagrees with {repo_source}: {sidecar_pin} != {repo_pin}."
            )
        return sidecar_pin, "sidecar_manifest"

    if repo_pin:
        return repo_pin, repo_source

    registry = _load_verified_registry()
    entry = registry.get(str(target))
    if isinstance(entry, dict) and _is_hex_sha256(entry.get("sha256")):
        recorded_size = entry.get("size_bytes")
        if recorded_size is not None and int(recorded_size) != target.stat().st_size:
            raise AcquisitionError(
                f"Model size mismatch against verified registry: expected {recorded_size}, got {target.stat().st_size}."
            )
        return entry["sha256"].lower(), "verified_registry"
    return None, None


def verify_qwn_integrity(
    path: Path | str,
    *,
    expected_sha256: Optional[str] = None,
    record_on_first_pass: bool = False,
) -> dict:
    """Validate structure, compute SHA-256, and fail closed without a trusted pin."""
    verify_flag = os.environ.get("QWANTO_VERIFY_SHA256", "").strip().lower()
    if verify_flag in ("0", "false", "no", "off"):
        raise AcquisitionError("Cannot bypass SHA-256 integrity verification via QWANTO_VERIFY_SHA256.")
    if record_on_first_pass:
        raise AcquisitionError(
            "Self-hashing trust-on-first-use (record_on_first_pass=True) is disabled; "
            "use register_verified_qwn() with a trusted expected_sha256 or manifest."
        )
    target = Path(path).resolve()
    validation = validate_qwn(target, include_hash=True)
    actual = (validation.get("sha256") or "").lower()
    if not _is_hex_sha256(actual):
        raise AcquisitionError("Failed to compute SHA-256 digest for QWN container.")

    pinned, pin_source = resolve_expected_qwn_sha256(target)

    env_expected = os.environ.get("QWANTO_EXPECTED_SHA256", "").strip()
    if env_expected:
        explicit_env = env_expected.lower()
        if not _is_hex_sha256(explicit_env):
            raise AcquisitionError("Invalid QWANTO_EXPECTED_SHA256 digest format.")
        if pinned and pinned != explicit_env:
            raise AcquisitionError(
                f"QWANTO_EXPECTED_SHA256 conflicts with {pin_source}: {pinned} != {explicit_env}."
            )
        pinned = explicit_env
        pin_source = pin_source or "env_expected_sha256"

    if expected_sha256 is not None and str(expected_sha256).strip():
        explicit = str(expected_sha256).strip().lower()
        if not _is_hex_sha256(explicit):
            raise AcquisitionError("Invalid expected SHA-256 format.")
        if pinned and pinned != explicit:
            raise AcquisitionError(
                f"Expected SHA-256 conflicts with {pin_source}: {pinned} != {explicit}."
            )
        pinned = explicit
        pin_source = "explicit_sha256"

    if not pinned:
        raise AcquisitionError(
            "Model SHA-256 integrity pin required: provide a trusted repository manifest, "
            "sidecar .manifest.json, verified registry entry, QWANTO_EXPECTED_SHA256, or expected_sha256."
        )
    if actual != pinned:
        raise AcquisitionError(
            f"Model integrity check failed (SHA-256 mismatch against {pin_source}): "
            f"expected {pinned}, got {actual}."
        )

    validation["integrity_verified"] = True
    validation["integrity_source"] = pin_source
    return validation


def register_verified_qwn(
    path: Path | str,
    *,
    expected_sha256: Optional[str] = None,
) -> dict:
    """Verify a .qwn model against a trusted pin or manifest, then record it explicitly."""
    target = Path(path).resolve()
    pinned, pin_source = resolve_expected_qwn_sha256(target)
    if not (expected_sha256 and str(expected_sha256).strip()) and not pinned and not os.environ.get("QWANTO_EXPECTED_SHA256", "").strip():
        raise AcquisitionError(
            "Explicit model registration requires expected_sha256, QWANTO_EXPECTED_SHA256, "
            "a sidecar .manifest.json, or a repository manifest."
        )
    validation = verify_qwn_integrity(
        target,
        expected_sha256=expected_sha256,
        record_on_first_pass=False,
    )
    record_verified_qwn(target, validation["sha256"], validation["size_bytes"])
    validation["registered"] = True
    return validation


def validate_qwn(path: Path | str, *, include_hash: bool = True) -> dict:
    """Validate QWN header, descriptor bounds, alignment, and optional hash."""
    from tools import qwn_convert

    target = Path(path)
    if not target.is_file():
        raise AcquisitionError(f"QWN output does not exist: {target}")
    info = qwn_convert.inspect_qwn(str(target))
    file_size = target.stat().st_size
    if file_size < qwn_convert.HEADER_SIZE or file_size % 8:
        raise AcquisitionError("QWN output has an invalid file size.")
    if info["tail_offset"] % qwn_convert.ALIGN:
        raise AcquisitionError("QWN tail block is not 4KiB aligned.")
    for tensor in info["tensors"]:
        if tensor["byte_offset"] % qwn_convert.ALIGN or tensor["byte_size"] % 64:
            raise AcquisitionError(f"QWN tensor is not aligned: {tensor['name']}")
        if tensor["byte_offset"] < qwn_convert.HEADER_SIZE or tensor["byte_offset"] + tensor["byte_size"] > file_size:
            raise AcquisitionError(f"QWN tensor is outside the file: {tensor['name']}")
    return {
        "format": "qwn",
        "size_bytes": file_size,
        "sha256": sha256_file(target) if include_hash else None,
        "info": info,
    }


def native_smoke_test(path: Path | str, executable: Optional[Path | str]) -> dict:
    if executable is None or not Path(executable).is_file():
        return {"status": "unavailable", "reason": "qwnrun executable is not available on this host"}
    try:
        model_path = Path(path).resolve()
        resolved_path = str(model_path)
        timeout_seconds = _native_smoke_timeout(model_path.stat().st_size)
        env = dict(os.environ)
        env["SERVE"] = "1"
        env["SNAP"] = resolved_path
        process = subprocess.Popen(
            [str(executable), resolved_path, "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=env,
            **_hidden_process_kwargs(),
        )
        stdout, stderr = process.communicate(input=b"PING\n", timeout=timeout_seconds)
        if b"PONG" in stdout:
            return {"status": "passed", "reason": "qwnrun opened the container and answered PING", "timeout_seconds": timeout_seconds}
        detail = stderr.decode("utf-8", "replace").strip()
        return {"status": "failed", "reason": detail or "qwnrun did not answer PING", "timeout_seconds": timeout_seconds}
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        return {"status": "failed", "reason": f"qwnrun smoke test timed out after {timeout_seconds} seconds", "timeout_seconds": timeout_seconds}
    except Exception as exc:
        return {"status": "failed", "reason": str(exc)}


def convert_to_qwn(
    source: Path | str,
    destination: Path | str,
    quant: str,
    *,
    qwnrun: Optional[Path | str] = None,
    overwrite: bool = False,
    cancel_check=None,
) -> dict:
    source_path = Path(source).resolve()
    target = Path(destination).resolve()
    if target.suffix.lower() != ".qwn":
        raise AcquisitionError("Conversion output must use the .qwn extension.")
    if target.exists() and not overwrite:
        raise AcquisitionError(f"Refusing to overwrite existing QWN output: {target.name}")
    source_format = detect_source_format(source_path)
    part = target.with_name(target.name + ".part")
    if part.exists():
        part.unlink()
    try:
        from tools import qwn_convert

        qwn_convert.convert_model(str(source_path), str(part), quant)
        if cancel_check is not None and cancel_check():
            raise AcquisitionError("Conversion cancelled by user")
        validation = validate_qwn(part)
        smoke = native_smoke_test(part, qwnrun)
        if smoke["status"] == "failed":
            raise AcquisitionError(f"Native qwnrun smoke test failed: {smoke['reason']}")
        if cancel_check is not None and cancel_check():
            raise AcquisitionError("Conversion cancelled by user")
        os.replace(part, target)
        source_hash = sha256_file(source_path) if source_path.is_file() else None
        manifest = {
            "schema_version": 1,
            "source": str(source_path),
            "source_format": source_format,
            "source_sha256": source_hash,
            "output": str(target),
            "output_sha256": validation["sha256"],
            "output_size_bytes": validation["size_bytes"],
            "quantization": quant,
            "qwn_validation": "passed",
            "native_smoke_test": smoke,
            "verification": "verified" if smoke["status"] == "passed" else "verified_container_smoke_unavailable",
        }
        manifest_path = target.with_name(target.name + ".manifest.json")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest
    except Exception:
        part.unlink(missing_ok=True)
        raise
