"""Resumable parallel downloader for a single public Hugging Face file.

The hub's single-stream download can stall for minutes on large LFS files.
This tool splits the file into byte ranges, fetches them concurrently with
retries, writes into a preallocated partial file, and only renames it into
place after the byte count (and, when advertised, the SHA-256) matches.

Usage:
    python c/tools/fetch_hf_file.py <url> <destination> [--workers 12]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

CHUNK = 8 * 1024 * 1024
USER_AGENT = "qwanto-model-fetcher/1.0"


def _head(url: str) -> tuple[int, str | None]:
    request = urllib.request.Request(url, method="HEAD",
                                     headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        size = int(response.headers.get("Content-Length", "0"))
        etag = response.headers.get("X-Linked-Etag") or response.headers.get("ETag")
    return size, etag.strip('"') if etag else None


def _fetch(url: str, start: int, end: int, attempts: int = 6) -> bytes:
    request = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{end}",
                      "User-Agent": USER_AGENT})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                data = response.read()
            if len(data) == end - start + 1:
                return data
            raise OSError(f"short range {start}-{end}: {len(data)} bytes")
        except (OSError, urllib.error.URLError) as exc:
            if attempt + 1 == attempts:
                raise
            print(f"  retry {start}-{end}: {exc}", file=sys.stderr, flush=True)
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError("unreachable")


def download(url: str, destination: Path, workers: int = 12,
             expected_sha256: str | None = None) -> Path:
    size, etag = _head(url)
    if size <= 0:
        raise SystemExit("server did not report a content length")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    manifest = destination.with_name(destination.name + ".part.chunks")
    ranges = [(start, min(start + CHUNK, size) - 1)
              for start in range(0, size, CHUNK)]
    completed: set[int] = set()
    if partial.exists() and manifest.exists():
        try:
            saved = json.loads(manifest.read_text())
            if int(saved.get("size", -1)) == size:
                completed = {int(i) for i in saved.get("done", [])
                             if 0 <= int(i) < len(ranges)}
                print(f"  resuming {len(completed)}/{len(ranges)} chunks",
                      flush=True)
        except (OSError, ValueError):
            completed = set()
    done = sum(end - start + 1 for i, (start, end) in enumerate(ranges)
               if i in completed)
    lock = threading.Lock()
    started = time.time()

    mode = "r+b" if partial.exists() else "wb"
    with partial.open(mode) as sink:
        sink.truncate(size)

    def save_manifest():
        temporary = manifest.with_suffix(manifest.suffix + ".tmp")
        temporary.write_text(json.dumps({"size": size,
                                         "done": sorted(completed)}))
        os.replace(temporary, manifest)

    def worker(index):
        nonlocal done
        if index in completed:
            return
        start, end = ranges[index]
        data = _fetch(url, start, end)
        with lock:
            with partial.open("r+b") as sink:
                sink.seek(start)
                sink.write(data)
            completed.add(index)
            done += len(data)
            if len(completed) % 8 == 0:
                save_manifest()
            pct = done * 100 // size
            if pct // 10 != (done - len(data)) * 100 // size // 10:
                rate = done / max(1e-6, time.time() - started) / 1e6
                print(f"  {pct}% {done/1e9:.2f}/{size/1e9:.2f} GB "
                      f"{rate:.1f} MB/s", flush=True)

    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, index) for index in range(len(ranges))]
        for future in as_completed(futures):
            future.result()
    save_manifest()

    actual = partial.stat().st_size
    if actual != size:
        raise SystemExit(f"size mismatch: {actual} != {size}")
    # The Hub's X-Linked-Etag is a Xet content hash, not the LFS SHA-256, so
    # it cannot be used to verify the resolved bytes.  Only an explicit
    # ``expected_sha256`` (from the Hub's lfs.sha256 metadata) is checked.
    if expected_sha256:
        digest = hashlib.sha256()
        with partial.open("rb") as stream:
            for block in iter(lambda: stream.read(16 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected_sha256.lower():
            raise SystemExit(
                f"sha256 mismatch: {digest.hexdigest()} != {expected_sha256}")
        print(f"  sha256 {expected_sha256} verified", flush=True)
    os.replace(partial, destination)
    try:
        manifest.unlink()
    except FileNotFoundError:
        pass
    print(f"DONE {destination} {size/1e9:.2f} GB in "
          f"{time.time()-started:.0f}s", flush=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("destination")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--sha256", default=None,
                        help="expected LFS SHA-256 (from the Hub API)")
    args = parser.parse_args()
    download(args.url, Path(args.destination), args.workers, args.sha256)


if __name__ == "__main__":
    main()
