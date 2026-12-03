"""Private, atomic file storage for original PDFs and extracted page text."""

from __future__ import annotations

import gzip
import json
import os
import tempfile
from pathlib import Path
from uuid import uuid4

from flask import current_app


class PrivateStorageError(OSError):
    """Private document storage could not safely read or write a file."""


def private_storage_root() -> Path:
    configured = current_app.config.get("PRIVATE_UPLOAD_FOLDER")
    root = Path(configured) if configured else Path(current_app.instance_path) / "private_uploads"
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            root.chmod(0o700)
        except OSError:
            pass
        return root.resolve()
    except OSError as exc:
        raise PrivateStorageError("Private document storage is unavailable.") from exc


def private_file_path(storage_key: str) -> Path:
    """Resolve a database key as a single filename within private storage."""
    if (
        not storage_key
        or storage_key in {".", ".."}
        or Path(storage_key).name != storage_key
        or "/" in storage_key
        or "\\" in storage_key
    ):
        raise PrivateStorageError("The document storage reference is invalid.")
    root = private_storage_root()
    target = (root / storage_key).resolve(strict=False)
    if target.parent != root:
        raise PrivateStorageError("The document storage reference is invalid.")
    return target


def _atomic_write(target: Path, data: bytes) -> None:
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".upload-", delete=False) as stream:
            temporary_name = stream.name
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary_name, 0o600)
        os.replace(temporary_name, target)
    except OSError as exc:
        if temporary_name:
            try:
                os.unlink(temporary_name)
            except OSError:
                pass
        raise PrivateStorageError("The uploaded document could not be stored safely.") from exc


def save_pdf(storage_key: str, data: bytes) -> None:
    _atomic_write(private_file_path(storage_key), data)


def save_extracted_pages(storage_key: str, pages: list[dict[str, str | int]]) -> None:
    try:
        payload = json.dumps(pages, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        compressed = gzip.compress(payload, compresslevel=6)
    except (TypeError, ValueError, UnicodeError) as exc:
        raise PrivateStorageError("Extracted page text could not be stored safely.") from exc
    _atomic_write(private_file_path(storage_key), compressed)


def load_extracted_pages(storage_key: str) -> list[dict[str, str | int]]:
    target = private_file_path(storage_key)
    try:
        with gzip.open(target, "rt", encoding="utf-8") as stream:
            pages = json.load(stream)
        if not isinstance(pages, list) or any(
            not isinstance(page, dict)
            or not isinstance(page.get("page_number"), int)
            or not isinstance(page.get("text"), str)
            for page in pages
        ):
            raise ValueError("Unexpected extracted-page data.")
        return pages
    except (OSError, EOFError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise PrivateStorageError("The saved text preview is unavailable.") from exc


def quarantine_files(storage_keys: list[str | None]) -> list[tuple[Path, Path]]:
    """Move files aside before a database deletion so failed commits can restore them."""
    root = private_storage_root()
    quarantine = root / ".deleting"
    try:
        quarantine.mkdir(mode=0o700, exist_ok=True)
        quarantine.chmod(0o700)
    except OSError:
        if not quarantine.is_dir():
            raise PrivateStorageError("The private deletion workspace is unavailable.")

    moves: list[tuple[Path, Path]] = []
    try:
        for key in dict.fromkeys(filter(None, storage_keys)):
            source = private_file_path(str(key))
            if not source.exists():
                continue
            staged = quarantine / f"{uuid4().hex}{source.suffix}"
            os.replace(source, staged)
            moves.append((source, staged))
        return moves
    except OSError as exc:
        restored = restore_quarantined(moves)
        message = (
            "The document files could not be prepared for deletion."
            if restored
            else "Deletion setup failed and some private files could not be restored."
        )
        raise PrivateStorageError(message) from exc


def restore_quarantined(moves: list[tuple[Path, Path]]) -> bool:
    restored = True
    for original, staged in reversed(moves):
        if staged.exists():
            try:
                os.replace(staged, original)
            except OSError:
                # Keep the private quarantine copy for manual recovery.
                restored = False
    return restored


def discard_quarantined(moves: list[tuple[Path, Path]]) -> bool:
    complete = True
    for _original, staged in moves:
        try:
            staged.unlink(missing_ok=True)
        except OSError:
            complete = False
    return complete


def remove_private_files(storage_keys: list[str | None]) -> None:
    for key in filter(None, storage_keys):
        private_file_path(str(key)).unlink(missing_ok=True)
