#!/usr/bin/env python3
"""
transcribe_video.py — Convenience entry point for FrameScript.

This script delegates directly to the CLI module so the tool can be run as:

    python transcribe_video.py --input video.mp4 --output ./out

Or via the package:

    python -m framescript.cli --input video.mp4 --output ./out

For the full option reference run:

    python transcribe_video.py --help
"""

import sys
from framescript.cli import main

if __name__ == "__main__":
    sys.exit(main())
