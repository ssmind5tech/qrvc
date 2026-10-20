#!/usr/bin/env python3
"""Run qrvc programs on a C-DAC ARIES board (THEJAS32 / VEGA ET1031): shorthand for
   python tools/qemu_run.py --board aries --port PORT ...

Example:
   python tools/aries_run.py --port /dev/ttyUSB0 examples/bell.qasm --shots 100
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qemu_run  # noqa: E402

if __name__ == "__main__":
    if "--board" not in sys.argv:
        sys.argv[1:1] = ["--board", "aries"]
    raise SystemExit(qemu_run.main())
