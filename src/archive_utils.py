"""
archive_utils.py
================
Utilities for working with the *official* AI4Mars archive on Zenodo.

The official merged release is a single 16.2 GB ZIP file.  Downloading it in
full is painful on a university connection and impossible on many laptop
connections.  Fortunately Zenodo's "content" endpoint supports HTTP Range
requests, and ZIP files store their table of contents at the **end** of the
archive.  That means we can:

1. fetch only the last few megabytes to read the ZIP central directory,
2. list every file inside the archive, and
3. extract *only* the members we actually need (e.g. 200 images + masks),

using a few megabytes of traffic instead of 16 GB.

This module implements a minimal seekable file-like object on top of HTTP
range requests and plugs it into Python's standard :mod:`zipfile` module.

Author note: this file is part of the Phase-1 (dataset acquisition) deliverable
of the "Mars Terrain Segmentation Using Deep Learning and U-Net" project.
"""

from __future__ import annotations

import io
import os
import re
import sys
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Pattern, Sequence, Tuple

try:  # requests is nicer (connection pooling, streaming), but urllib is stdlib
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore


DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB per range request
#: Chunk size used when extracting individual members.  The EDR images are
#: ~337 kB each, so a 4 MiB block would transfer four times more data than
#: necessary - which is exactly what makes a large download crawl.
MEMBER_CHUNK_BYTES = 1024 * 1024
USER_AGENT = "mars-terrain-segmentation/phase1 (academic project; contact: student@example.com)"

#: Minimum number of seconds between two range requests (process wide).
#: Zenodo answers with HTTP 429 when a client hammers the archive.
REQUEST_INTERVAL_SECONDS = 0.2
#: How many times a rate-limited request is retried.
MAX_RETRIES = 6

_rate_lock = threading.Lock()
_last_request_at = [0.0]


def _throttle() -> None:
    """Block until the global request interval has elapsed."""
    with _rate_lock:
        now = time.monotonic()
        wait = REQUEST_INTERVAL_SECONDS - (now - _last_request_at[0])
        if wait > 0:
            time.sleep(wait)
            now = time.monotonic()
        _last_request_at[0] = now


# ---------------------------------------------------------------------------
# A seekable, read-only file object backed by HTTP Range requests
# ---------------------------------------------------------------------------
class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable file-like object over an HTTP(S) resource.

    Parameters
    ----------
    url:
        Direct URL of the resource (must honour ``Range`` requests).
    size:
        Total size in bytes (obtained from a HEAD request when omitted).
    chunk_size:
        Size of the cached HTTP range blocks.
    session:
        Optional pre-built :class:`requests.Session`.
    """

    def __init__(
        self,
        url: str,
        size: Optional[int] = None,
        chunk_size: int = DEFAULT_CHUNK_BYTES,
        session=None,
    ) -> None:
        super().__init__()
        self.url = url
        self.chunk_size = chunk_size
        self._session = session or (requests.Session() if requests else None)
        self._size = size
        self._pos = 0
        self._cache: Dict[int, bytes] = {}
        self._bytes_fetched = 0
        self._requests_made = 0
        if self._size is None:
            self._size = self._probe_size()

    # -- basic properties ---------------------------------------------------
    @property
    def size(self) -> int:
        return int(self._size or 0)

    @property
    def bytes_fetched(self) -> int:
        return self._bytes_fetched

    @property
    def requests_made(self) -> int:
        return self._requests_made

    # -- HTTP helpers -------------------------------------------------------
    def _probe_size(self) -> int:
        """Determine the resource size via a HEAD request."""
        if self._session is not None:
            resp = self._session.head(self.url, allow_redirects=True, timeout=60)
            resp.raise_for_status()
            length = resp.headers.get("Content-Length")
            if length is None:
                raise RuntimeError(
                    f"Server did not return Content-Length for {self.url}; "
                    "range requests cannot be used."
                )
            return int(length)
        import urllib.request

        req = urllib.request.Request(self.url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as resp:  # nosec B310
            return int(resp.headers["Content-Length"])

    def _fetch_range(self, start: int, end: int) -> bytes:
        """Download bytes [start, end] inclusive (with retry + throttle)."""
        delay = 2.0
        for attempt in range(MAX_RETRIES):
            _throttle()
            try:
                if self._session is not None:
                    headers = {"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT}
                    resp = self._session.get(
                        self.url, headers=headers, timeout=300, allow_redirects=True
                    )
                    if resp.status_code == 429:
                        raise requests.HTTPError("429 Too Many Requests", response=resp)
                    resp.raise_for_status()
                    data = resp.content
                else:
                    import urllib.request

                    req = urllib.request.Request(
                        self.url, headers={"Range": f"bytes={start}-{end}",
                                           "User-Agent": USER_AGENT}
                    )
                    with urllib.request.urlopen(req, timeout=300) as resp:  # nosec B310
                        data = resp.read()
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status == 429 and attempt < MAX_RETRIES - 1:
                    time.sleep(delay)
                    delay = min(delay * 2, 60.0)
                    continue
                raise
            self._requests_made += 1
            self._bytes_fetched += len(data)
            return data
        raise IOError("Range request failed after all retries")  # pragma: no cover

    def _block(self, block_index: int) -> bytes:
        """Return (and cache) one aligned chunk of the remote file."""
        if block_index in self._cache:
            return self._cache[block_index]
        start = block_index * self.chunk_size
        end = min(start + self.chunk_size, self.size) - 1
        data = self._fetch_range(start, end)
        self._cache[block_index] = data
        return data

    # -- io.RawIOBase interface --------------------------------------------
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.size + offset
        else:  # pragma: no cover
            raise ValueError(f"Invalid whence: {whence}")
        self._pos = max(0, min(new_pos, self.size))
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.size - self._pos
        size = min(size, self.size - self._pos)
        if size <= 0:
            return b""

        out = bytearray()
        remaining = size
        while remaining > 0:
            block_index = self._pos // self.chunk_size
            block = self._block(block_index)
            offset_in_block = self._pos - block_index * self.chunk_size
            take = min(remaining, len(block) - offset_in_block)
            if take <= 0:  # pragma: no cover - defensive
                break
            out.extend(block[offset_in_block:offset_in_block + take])
            self._pos += take
            remaining -= take
        return bytes(out)


# ---------------------------------------------------------------------------
# ZIP helpers built on top of HttpRangeFile
# ---------------------------------------------------------------------------
@dataclass
class ZipEntry:
    """One member of the remote ZIP archive."""

    name: str
    size: int
    compressed_size: int

    @property
    def is_dir(self) -> bool:
        return self.name.endswith("/")


def open_remote_zip(url: str, chunk_size: int = DEFAULT_CHUNK_BYTES):
    """Open the remote ZIP and return ``(zipfile.ZipFile, HttpRangeFile)``.

    The caller is responsible for keeping the ``HttpRangeFile`` alive for as
    long as the ``ZipFile`` is used.
    """
    handle = HttpRangeFile(url, chunk_size=chunk_size)
    zf = zipfile.ZipFile(handle)  # type: ignore[arg-type]
    return zf, handle


def list_remote_zip(
    url: str,
    chunk_size: int = DEFAULT_CHUNK_BYTES,
    verbose: bool = True,
) -> List[ZipEntry]:
    """List every file inside a remote ZIP using range requests only.

    Only the ZIP central directory is transferred (a few MB for this archive),
    so this is cheap even for multi-gigabyte archives.
    """
    zf, handle = open_remote_zip(url, chunk_size=chunk_size)
    try:
        entries = [
            ZipEntry(name=info.filename, size=info.file_size, compressed_size=info.compress_size)
            for info in zf.infolist()
        ]
    finally:
        zf.close()
    if verbose:
        print(f"[archive] {len(entries):,} entries listed from {url}")
        print(f"[archive] downloaded {handle.bytes_fetched / 1e6:.2f} MB "
              f"in {handle.requests_made} range request(s)")
    return entries


def compile_matcher(patterns: Sequence[str]) -> Pattern[str]:
    """Turn a list of glob-ish patterns into one compiled regex.

    Supported syntax
    ----------------
    * ``*``  matches any number of characters (including ``/``)
    * ``?``  matches exactly one character
    * ``**`` same as ``*`` (kept for readability)

    Everything else is matched literally.
    """
    parts = []
    for pattern in patterns:
        regex = re.escape(pattern)
        regex = regex.replace(r"\*\*", "\x00").replace(r"\*", "[^/]*").replace(r"\x00", ".*")
        regex = regex.replace(r"\?", ".")
        parts.append(f"(?:{regex})")
    return re.compile("|".join(parts))


def extract_remote_zip(
    url: str,
    patterns: Sequence[str],
    destination: Path,
    max_members: Optional[int] = None,
    overwrite: bool = False,
    verbose: bool = True,
) -> List[Path]:
    """Extract the members of a remote ZIP that match ``patterns``.

    Parameters
    ----------
    url:
        Direct content URL of the archive.
    patterns:
        Glob patterns such as ``"ai4mars-dataset-merged-0.6/msl/labels/test/*"``.
    destination:
        Root folder where the files are written.
    max_members:
        Stop after this many extracted files (useful for sampling).
    overwrite:
        If ``False`` (default) already-existing files are skipped.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    matcher = compile_matcher(patterns)

    zf, handle = open_remote_zip(url)
    written: List[Path] = []
    try:
        for info in zf.infolist():
            if info.is_dir() or not matcher.match(info.filename):
                continue
            target = destination / Path(info.filename)
            if target.exists() and not overwrite:
                if verbose:
                    print(f"[archive] skip (exists): {target}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                while True:
                    buf = src.read(1024 * 1024)
                    if not buf:
                        break
                    dst.write(buf)
            written.append(target)
            if verbose:
                print(f"[archive] wrote {target}  ({info.file_size / 1e3:.0f} kB)")
            if max_members is not None and len(written) >= max_members:
                break
    finally:
        zf.close()
    if verbose:
        print(f"[archive] extracted {len(written)} file(s); "
              f"downloaded {handle.bytes_fetched / 1e6:.2f} MB")
    return written


def _read_member_with_handle(handle, header_offset: int, compress_size: int,
                            compress_type: int) -> bytes:
    """Read one ZIP member's *data* using a seekable handle.

    The central directory already tells us how many compressed bytes the
    member has, so the local header only has to be read to find the exact
    start of the data (the file name and extra field lengths are stored
    there).  This is what makes a *parallel* extraction possible: every
    worker can use its own HTTP handle without stepping on the others.
    """
    import struct
    import zlib

    handle.seek(header_offset)
    header = handle.read(30)
    if len(header) < 30:
        raise IOError("Truncated local file header")
    signature = struct.unpack("<I", header[:4])[0]
    if signature != 0x04034B50:
        raise IOError(f"Bad local file header signature: 0x{signature:08X}")
    name_len, extra_len = struct.unpack("<HH", header[26:30])

    data_offset = header_offset + 30 + name_len + extra_len
    handle.seek(data_offset)
    raw = handle.read(compress_size)
    if len(raw) < compress_size:
        raise IOError("Truncated member data")

    if compress_type == 8:                      # deflate
        return zlib.decompress(raw, -15)
    if compress_type == 0:                      # stored
        return raw
    raise IOError(f"Unsupported compression method: {compress_type}")


def extract_members(
    url: str,
    names: Sequence[str],
    destination: Path,
    overwrite: bool = False,
    verbose: bool = True,
    progress_every: int = 250,
    workers: int = 4,
    chunk_size: int = MEMBER_CHUNK_BYTES,
) -> List[Path]:
    """Extract an explicit list of members from a remote ZIP.

    Unlike :func:`extract_remote_zip`, which matches glob patterns, this
    function fetches exactly the listed member names.  That is what makes it
    possible to *screen* the cheap label files first and download only the
    images that are actually needed.

    The extraction runs with a small thread pool: every worker owns its own
    HTTP handle, so several range requests are in flight at the same time.
    The per-file latency of a range request (not the bandwidth) is the
    bottleneck when thousands of members are pulled out of a 16 GB archive.

    All requests share a global throttle, and a rate-limited answer (HTTP
    429) is retried with an exponential back-off - Zenodo does not tolerate
    an aggressive client.

    Members that already exist on disk are skipped unless ``overwrite`` is set.
    """
    import zipfile
    from concurrent.futures import ThreadPoolExecutor

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    wanted = set(names)

    # -- 1. the central directory (one read, shared by all workers) --------
    zf, handle = open_remote_zip(url)
    try:
        plan: Dict[str, Tuple[int, int, int]] = {}
        for info in zf.infolist():
            if info.is_dir() or info.filename not in wanted:
                continue
            plan[info.filename] = (info.header_offset, info.compress_size,
                                   info.compress_type)
    finally:
        zf.close()

    todo = [name for name in plan
            if overwrite or not (destination / Path(name)).exists()]
    if verbose:
        print(f"[archive] {len(todo):,} members to fetch "
              f"({len(plan) - len(todo):,} already present)", flush=True)
    if not todo:
        return []

    written: List[Path] = []
    failed: Dict[str, str] = {}
    lock = threading.Lock()
    counter = {"n": 0, "bytes": 0}

    def fetch(name: str) -> Optional[Path]:
        header_offset, compress_size, compress_type = plan[name]
        target = destination / Path(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            # One HTTP handle per worker thread: creating a handle means a
            # HEAD request, so it must be reused for every member of that
            # thread.
            local = getattr(_tls, "handle", None)
            if local is None:
                local = HttpRangeFile(url, chunk_size=chunk_size)
                _tls.handle = local
            data = _read_member_with_handle(local, header_offset, compress_size,
                                            compress_type)
        except Exception as exc:
            # A single unreachable member must not abort a download of
            # thousands of files - the error is collected and reported.
            with lock:
                failed[name] = f"{type(exc).__name__}: {exc}"
            return None

        tmp = target.with_suffix(target.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(target)
        with lock:
            counter["n"] += 1
            counter["bytes"] += len(data)
            if verbose and counter["n"] % progress_every == 0:
                print(f"[archive] {counter['n']:,} / {len(todo):,} members "
                      f"({counter['bytes'] / 1e6:.1f} MB)", flush=True)
        return target

    workers = max(1, int(workers))
    _tls = threading.local()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(fetch, todo):
            if result is not None:
                written.append(result)

    if verbose:
        print(f"[archive] extracted {len(written)} file(s); "
              f"downloaded {counter['bytes'] / 1e6:.2f} MB with "
              f"{workers} worker(s)", flush=True)
    if failed:
        print(f"[archive] {len(failed)} member(s) could not be fetched; "
              f"re-run the command to retry them:", flush=True)
        for name, reason in list(failed.items())[:10]:
            print(f"           {name}  ({reason})", flush=True)
    return written


def summarise_tree(entries: Iterable[ZipEntry], max_depth: int = 3) -> str:
    """Build a human readable directory tree from a list of ZIP entries."""
    tree: Dict[str, int] = {}
    for entry in entries:
        if entry.is_dir:
            continue
        parts = Path(entry.name).parts
        key = "/".join(parts[:max_depth])
        tree[key] = tree.get(key, 0) + 1
    lines = []
    for key in sorted(tree):
        lines.append(f"  {key:<80} {tree[key]:>9,} files")
    return "\n".join(lines)


def human_bytes(n: float) -> str:
    """Format a byte count for humans."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:,.1f} {unit}"
        n /= 1024.0
    return f"{n:,.1f} PB"


if __name__ == "__main__":  # pragma: no cover - small CLI for manual use
    url = (
        "https://zenodo.org/api/records/15995036/files/"
        "ai4mars-dataset-merged-0.6.zip/content"
    )
    entries = list_remote_zip(url)
    print(summarise_tree(entries))
