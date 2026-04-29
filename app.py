from __future__ import annotations

import sys
from pathlib import Path

from streamlit.web import cli as stcli


def main() -> int:
    target_app = Path(__file__).resolve().with_name("streamlit_app.py")
    sys.argv = ["streamlit", "run", str(target_app)]
    return stcli.main()


if __name__ == "__main__":
    raise SystemExit(main())

