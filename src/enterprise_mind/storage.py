"""上傳檔案的落地與 hash 計算。"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path
from typing import BinaryIO


class FileTooLarge(ValueError):
    pass


def save_stream(src: BinaryIO, tmp_dir: Path, max_bytes: int) -> tuple[Path, str, int]:
    """把上傳串流寫到暫存檔，同時計算 SHA-256。回傳（暫存路徑, hash, 位元組數）。"""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    size = 0
    fd, tmp_name = tempfile.mkstemp(dir=tmp_dir, suffix=".part")
    tmp = Path(tmp_name)
    try:
        with open(fd, "wb") as out:
            while chunk := src.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise FileTooLarge(f"檔案超過上限 {max_bytes // (1024 * 1024)} MB")
                h.update(chunk)
                out.write(chunk)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp, h.hexdigest(), size


def place_file(tmp: Path, upload_dir: Path, kb_id: str, content_hash: str, suffix: str) -> Path:
    dest_dir = upload_dir / kb_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{content_hash}{suffix.lower()}"
    if dest.exists():
        tmp.unlink(missing_ok=True)
    else:
        shutil.move(str(tmp), dest)
    return dest


def remove_file(path: str | Path) -> None:
    Path(path).unlink(missing_ok=True)
