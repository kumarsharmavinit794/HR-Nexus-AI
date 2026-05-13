import re
import uuid
from pathlib import Path

from ..config import settings


ALLOWED_DEPARTMENTS = ("HR", "Finance", "IT", "Operations", "General")
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def ensure_directories() -> None:
    for directory in (settings.vector_db_path, settings.hr_docs_path, settings.log_dir):
        Path(directory).mkdir(parents=True, exist_ok=True)


def get_file_extension(filename: str) -> str:
    return Path(filename).suffix.lower().lstrip(".")


def normalize_department(department: str | None) -> str | None:
    if department is None:
        return None

    normalized = department.strip()
    if not normalized:
        return None

    allowed_departments = {value.lower(): value for value in ALLOWED_DEPARTMENTS}
    if normalized.lower() not in allowed_departments:
        allowed = ", ".join(ALLOWED_DEPARTMENTS)
        raise ValueError(f"department must be one of: {allowed}")

    return allowed_departments[normalized.lower()]


def sanitize_filename(filename: str) -> str:
    original_name = Path(filename).name
    suffix = Path(original_name).suffix.lower()
    stem = Path(original_name).stem

    safe_stem = SAFE_FILENAME_RE.sub("_", stem).strip("._") or "document"
    safe_suffix = SAFE_FILENAME_RE.sub("", suffix)

    return f"{safe_stem}{safe_suffix}"


def build_storage_path(filename: str) -> Path:
    safe_name = sanitize_filename(filename)
    return Path(settings.hr_docs_path) / f"{uuid.uuid4().hex}_{safe_name}"
