import re
import hashlib


def normalize_text(text: str) -> str:
    """
    Conservative cleanup only. Do not aggressively rewrite technical content:
    symbols, units, numbering, and table delimiters matter in building codes.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    # Remove trailing whitespace while preserving line/table structure.
    lines = [line.rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compact_metadata_text(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        value = " > ".join(str(item) for item in value if item is not None)
    value = re.sub(r"\s+", " ", str(value)).strip()
    return value or None
