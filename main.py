"""Root entrypoint matching .github/workflows/daily_2d_video_agent.yml (`python main.py`)."""

from __future__ import annotations

import sys

from src.main import main

if __name__ == "__main__":
    sys.exit(main())
