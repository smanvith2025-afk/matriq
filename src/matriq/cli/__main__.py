"""Allow `python -m matriq.cli` invocation."""
from matriq.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
