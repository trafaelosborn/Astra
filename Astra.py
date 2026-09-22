"""Compatibility entry point; install the package before using this launcher."""

from astra.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
