"""Standard-library-only data and verified artifact preparation for the notebook."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import uuid
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import zipfile


DATASET_NAME = "Beach Bird Detection Dataset v1.0"
DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/liugalhigh/beach-bird"
DATASET_SHA256 = "ea59eb2c125042a5e84cfb8c9b5dc0caa304a5b43b85ed66bcbcfa027743e5c2"
MAX_BYTES = 1024**3
MAX_FILES = 10000
CHUNK = 1024**2


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checksum(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError("A complete SHA-256 checksum is required.")
    return value.lower()


def _plain_path(path):
    """Reject existing symlinks and Windows junction/reparse components."""
    path = Path(os.path.abspath(path))
    for component in (path, *path.parents):
        try:
            info = component.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError(f"Symlink or reparse point is not allowed: {component}")
    return path


def _under(path, boundary):
    boundary = _plain_path(boundary).resolve()
    path = _plain_path(path)
    resolved = path.resolve()
    if resolved != boundary and boundary not in resolved.parents:
        raise ValueError("A file operation would leave its permitted directory.")
    return path


def _member_name(name):
    """Validate ZIP/manifest paths on both Windows and POSIX hosts."""
    if not isinstance(name, str) or not name or "\x00" in name or "\\" in name:
        raise ValueError("Invalid archive or manifest path.")
    if name.startswith("/") or ":" in name:
        raise ValueError(f"Absolute/archive stream path is forbidden: {name}")
    name = name.rstrip("/")
    parts = name.split("/")
    if not name or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Archive traversal or empty path component: {name}")
    reserved = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
    for part in parts:
        if (
            part.endswith((".", " "))
            or any(ord(char) < 32 for char in part)
            or any(char in '<>"|?*' for char in part)
            or part.split(".", 1)[0].upper() in reserved
        ):
            raise ValueError(f"Unsafe Windows filename in archive: {name}")
    return PurePosixPath(*parts).as_posix()


def safe_extract(zip_path, dest, allowed_prefixes=None):
    """Extract regular files only, with path checks and strict resource limits.

    Prefixes refer to archive-relative paths. Every entry is validated, including
    entries excluded by the prefix filter. Existing files are replaced atomically.
    """
    dest = _plain_path(dest)
    prefixes = (
        None if allowed_prefixes is None else tuple(_member_name(p) for p in allowed_prefixes)
    )
    extracted = []
    with zipfile.ZipFile(zip_path) as archive:
        infos = archive.infolist()
        if len(infos) > MAX_FILES or sum(info.file_size for info in infos) > MAX_BYTES:
            raise ValueError("Archive exceeds the 10,000-entry / 1 GiB extraction limit.")
        seen, accepted = set(), []
        for info in infos:
            name = _member_name(info.filename)
            folded = name.casefold()
            if folded in seen:
                raise ValueError(f"Duplicate or case-colliding archive entry: {name}")
            seen.add(folded)
            mode = (info.external_attr >> 16) & 0xFFFF
            kind = stat.S_IFMT(mode)
            if kind not in (0, stat.S_IFREG, stat.S_IFDIR) or info.external_attr & 0x400:
                raise ValueError(f"Archive contains a symlink/reparse/special entry: {name}")
            if info.flag_bits & 1:
                raise ValueError("Encrypted archives are not supported.")
            target = _under(dest.joinpath(*PurePosixPath(name).parts), dest)
            if prefixes is None or any(name == p or name.startswith(p + "/") for p in prefixes):
                accepted.append((info, target))
        dest.mkdir(parents=True, exist_ok=True)
        total = 0
        for info, target in accepted:
            _under(target, dest)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            _under(target, dest)
            temporary = None
            try:
                temporary = _under(target.parent / f".extract-{uuid.uuid4().hex}.part", dest)
                with archive.open(info) as source, temporary.open("xb") as output:
                    size = 0
                    for chunk in iter(lambda: source.read(CHUNK), b""):
                        size += len(chunk)
                        total += len(chunk)
                        if size > info.file_size or total > MAX_BYTES:
                            raise ValueError("Archive exceeded its declared extraction size.")
                        output.write(chunk)
                    if size != info.file_size:
                        raise ValueError("Archive member size does not match its declaration.")
                _under(target, dest)
                os.replace(temporary, target)
                extracted.append(target)
            finally:
                if temporary is not None and temporary.exists():
                    _under(temporary, dest).unlink()
    return extracted


def download(url, dest, expected_sha256=None):
    """Download with socket timeouts; publish only a complete verified file."""
    expected = _checksum(expected_sha256) if expected_sha256 is not None else None
    if urlparse(url).scheme not in {"https", "http"}:
        raise ValueError("Downloads require an HTTP or HTTPS URL.")
    dest = _plain_path(dest)
    if dest.is_file() and expected is not None and sha256(dest) == expected:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = _plain_path(dest.with_name(f".{dest.name}-{uuid.uuid4().hex}.part"))
    print(f"Downloading {dest.name}...", flush=True)
    digest, count = hashlib.sha256(), 0
    try:
        request = Request(url, headers={"User-Agent": "BeachBirdNotebook/1.0"})
        with urlopen(request, timeout=45) as source:
            length = source.headers.get("Content-Length")
            declared = int(length) if length is not None else None
            if declared is not None and (declared < 0 or declared > MAX_BYTES):
                raise ValueError("Download exceeds the 1 GiB size limit.")
            with partial.open("wb") as output:
                for chunk in iter(lambda: source.read(CHUNK), b""):
                    count += len(chunk)
                    if count > MAX_BYTES:
                        raise ValueError("Download exceeds the 1 GiB size limit.")
                    digest.update(chunk)
                    output.write(chunk)
            if declared is not None and count != declared:
                raise ValueError("Incomplete download: Content-Length does not match.")
        if expected is not None and digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {dest.name}.")
        _plain_path(dest)
        os.replace(partial, dest)
    finally:
        if partial.exists():
            _plain_path(partial).unlink()
    return dest


def _is_dataset(path):
    # Do not mistake an interrupted extraction for the complete assigned release.
    for split, expected in (("train", 1369), ("val", 291), ("test", 240)):
        images, labels = path / "images" / split, path / "labels" / split
        if not images.is_dir() or not labels.is_dir():
            return False
        paths = [p for p in images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if len(paths) != expected or any(not (labels / f"{p.stem}.txt").is_file() for p in paths):
            return False
    return True


def _bounded_datasets(base, max_depth=3):
    pending, seen = [(Path(base), 0)], 0
    while pending and seen < 200:
        path, depth = pending.pop(0)
        if not path.is_dir() or path.is_symlink():
            continue
        seen += 1
        if _is_dataset(path):
            yield path
            continue
        if depth < max_depth:
            children = sorted(path.iterdir(), key=lambda p: p.name)
            for child in children:
                if child.name.startswith(".") or child.name in {
                    "images",
                    "labels",
                    "annotation screenshot",
                }:
                    continue
                if child.is_dir() and not child.is_symlink():
                    pending.append((child, depth + 1))


def find_dataset(ROOT, WORK):
    """Prefer supplied data; otherwise fetch the exact assigned public release."""
    root, work = Path(ROOT).resolve(), _plain_path(WORK).resolve()
    override = os.environ.get("BIRDCV_DATA_DIR")
    if override:
        candidate = Path(override).expanduser().resolve()
        if not _is_dataset(candidate):
            raise ValueError(
                "BIRDCV_DATA_DIR must point to the assigned dataset with all images and labels."
            )
        print("Using the supplied Beach Bird dataset.", flush=True)
        return candidate
    candidates = [
        root / "data" / "beach-bird" / DATASET_NAME,
        root / "data" / DATASET_NAME,
        work / "data" / DATASET_NAME,
        root,
    ]
    for candidate in candidates:
        if _is_dataset(candidate):
            print("Using the local Beach Bird dataset.", flush=True)
            return candidate.resolve()
    for base in (root / "data", work / "data"):
        for candidate in _bounded_datasets(base):
            print("Using the local Beach Bird dataset.", flush=True)
            return candidate.resolve()
    work.mkdir(parents=True, exist_ok=True)
    archive = _under(work / "downloads" / "beach-bird.zip", work)
    try:
        download(DATASET_URL, archive, DATASET_SHA256)
    except (OSError, ValueError) as error:
        raise RuntimeError(
            "Could not download or verify the assigned Kaggle release. "
            "Extract Beach Bird Detection Dataset v1.0 under data/ or set BIRDCV_DATA_DIR."
        ) from error
    keep = [
        f"{DATASET_NAME}/{name}"
        for name in (
            "images",
            "labels",
            "manifest.csv",
            "dataset_manifest.csv",
            "dataset.yaml",
            "README_CN_EN.md",
            "LICENSE.md",
            "dataset_report.json",
        )
    ]
    safe_extract(archive, _under(work / "data", work), allowed_prefixes=keep)
    dataset = _under(work / "data" / DATASET_NAME, work)
    if not _is_dataset(dataset):
        raise ValueError("The verified archive did not provide the expected dataset layout.")
    return dataset
