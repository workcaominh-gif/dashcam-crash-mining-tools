#!/usr/bin/env bash
# Planning, fold and window logic of the clip builder (plain Python, no video files).
cd "$(dirname "$0")/.." && python3 -m pytest -q tests
