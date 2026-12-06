"""Allow ``python -m benchmark`` as an alias for the full benchmark run."""

from .run import main

raise SystemExit(main())
