"""Set the Python version in base.yml from .python-version, so conda and uv use the same Python."""

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    """Rewrite the ``- python=...`` dependency of base.yml if it differs."""
    version = (PROJECT_ROOT / ".python-version").read_text().strip()
    base = PROJECT_ROOT / "base.yml"
    text = base.read_text()
    updated, n = re.subn(r"(?m)^(\s*- python=).*$", rf"\g<1>{version}", text)
    if n != 1:
        sys.exit("base.yml needs exactly one '- python=' dependency line")
    if updated != text:
        base.write_text(updated)
        print(f"base.yml: python={version}")


if __name__ == "__main__":
    main()
