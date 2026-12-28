"""Utilities for downloading and reading raw Vietnamese SMS datasets."""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Iterable

import pandas as pd

from src.config import DATA_RAW_DIR, HF_DATASET_REPO, RAW_FILES

USER_AGENT = "SMS-Scam-Detection-Loader/1.0"


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _http_get_bytes(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _find_repo_file_paths(
    repo_id: str,
    target_names: Iterable[str],
    prefix: str = "",
) -> Dict[str, str]:
    """Recursively inspect Hugging Face dataset tree API to locate files."""
    remaining = set(target_names)
    found: Dict[str, str] = {}

    encoded_prefix = f"/{urllib.parse.quote(prefix)}" if prefix else ""
    api_url = f"https://huggingface.co/api/datasets/{repo_id}/tree/main{encoded_prefix}"
    payload = json.loads(_http_get_bytes(api_url).decode("utf-8"))

    subdirs = []
    for entry in payload:
        entry_type = entry.get("type")
        entry_path = entry.get("path", "")
        if entry_type == "file":
            filename = Path(entry_path).name
            if filename in remaining and filename not in found:
                found[filename] = entry_path
        elif entry_type == "directory":
            subdirs.append(entry_path)

    for subdir in subdirs:
        if len(found) == len(remaining):
            break
        nested = _find_repo_file_paths(
            repo_id=repo_id,
            target_names=remaining - set(found.keys()),
            prefix=subdir,
        )
        found.update(nested)

    return found


def _download_binary(url: str, destination: Path, timeout: int = 120) -> int:
    """Stream-download a URL directly to disk as raw bytes."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    total_bytes = 0
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, tmp_path.open("wb") as out:
            while True:
                chunk = response.read(65536)
                if not chunk:
                    break
                out.write(chunk)
                total_bytes += len(chunk)
        tmp_path.replace(destination)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return total_bytes


def download_raw_datasets(
    overwrite: bool = False,
    repo_id: str = HF_DATASET_REPO,
    filenames: Iterable[str] = RAW_FILES,
    dest_dir: Path = DATA_RAW_DIR,
) -> Dict[str, Dict[str, object]]:
    """Download raw CSV files unmodified into data/raw/ and return file metadata."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    filenames_list = list(filenames)
    fallback_paths: Dict[str, str] | None = None
    results: Dict[str, Dict[str, object]] = {}

    for filename in filenames_list:
        dest_path = dest_dir / filename
        if dest_path.exists() and not overwrite:
            size_bytes = dest_path.stat().st_size
            sha256 = compute_sha256(dest_path)
            results[filename] = {
                "path": str(dest_path),
                "size_bytes": size_bytes,
                "sha256": sha256,
                "status": "existing",
            }
            print(f"[SKIP] {filename} already exists ({size_bytes:,} bytes, sha256={sha256})")
            continue

        direct_url = (
            f"https://huggingface.co/datasets/{repo_id}/resolve/main/"
            f"{urllib.parse.quote(filename)}"
        )
        try:
            size_bytes = _download_binary(direct_url, dest_path)
            used_url = direct_url
        except urllib.error.HTTPError as err:
            if err.code != 404:
                raise
            if fallback_paths is None:
                fallback_paths = _find_repo_file_paths(repo_id=repo_id, target_names=filenames_list)
            repo_path = fallback_paths.get(filename)
            if not repo_path:
                raise FileNotFoundError(
                    f"Could not locate '{filename}' in Hugging Face repo '{repo_id}'."
                ) from err
            resolved_url = (
                f"https://huggingface.co/datasets/{repo_id}/resolve/main/"
                f"{urllib.parse.quote(repo_path)}"
            )
            size_bytes = _download_binary(resolved_url, dest_path)
            used_url = resolved_url

        sha256 = compute_sha256(dest_path)
        results[filename] = {
            "path": str(dest_path),
            "size_bytes": size_bytes,
            "sha256": sha256,
            "url": used_url,
            "status": "downloaded",
        }
        print(f"[OK] {filename}: {size_bytes:,} bytes, sha256={sha256}")

    return results


def load_raw_csv(filename: str, raw_dir: Path = DATA_RAW_DIR) -> pd.DataFrame:
    """Read a raw CSV file from data/raw/ in read-only mode without modifying it."""
    if filename not in RAW_FILES:
        raise ValueError(f"Unsupported raw filename '{filename}'. Expected one of {RAW_FILES}.")
    file_path = raw_dir / filename
    if not file_path.exists():
        raise FileNotFoundError(f"Raw dataset file not found: {file_path}")
    return pd.read_csv(file_path, keep_default_na=True)


if __name__ == "__main__":
    download_raw_datasets(overwrite=False)
