#!/bin/sh
# Pheasant NMR installer for Linux: all the work is done by install.py (the same script on Linux, macOS and Windows).
#   bin/install.sh [options]      same as: python3 bin/install.py [options]      (see: python3 bin/install.py --help)
exec "${PHEASANT_PYTHON:-python3}" "$(cd "$(dirname "$0")" && pwd)/install.py" "$@"
