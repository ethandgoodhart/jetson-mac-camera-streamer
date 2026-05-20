#!/usr/bin/env bash
set -euo pipefail

PORT="${1:-5000}"

exec ffplay \
  -fflags nobuffer \
  -flags low_delay \
  -framedrop \
  "udp://@:${PORT}?fifo_size=1000000&overrun_nonfatal=1"
