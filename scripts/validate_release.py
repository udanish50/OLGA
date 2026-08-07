from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCKED_SUFFIXES = {
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".h5",
    ".hdf5",
    ".xlsx",
    ".xls",
    ".parquet",
    ".feather",
    ".pkl",
    ".pickle",
    ".nii",
    ".mha",
    ".mhd",
    ".dcm",
}
SECRET_PATTERNS = [
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
]
SKIP = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
TEXT_SUFFIXES = {".py", ".md", ".toml", ".yaml", ".yml", ".txt", ".cff", ".bib", ".sh", ".json"}


def main() -> None:
    failures: list[str] = []
    scanned = 0
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in SKIP for part in path.parts):
            continue
        scanned += 1
        rel = path.relative_to(ROOT)
        suffixes = path.suffixes
        suffix = ".nii.gz" if suffixes[-2:] == [".nii", ".gz"] else path.suffix.lower()
        if suffix in BLOCKED_SUFFIXES:
            failures.append(f"Blocked research artifact: {rel}")
        if path.suffix.lower() in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pattern in SECRET_PATTERNS:
                if pattern.search(text):
                    failures.append(f"Possible secret in: {rel}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(
        f"Release validation passed: scanned {scanned} files; no blocked artifacts or obvious secrets found."
    )


if __name__ == "__main__":
    main()
