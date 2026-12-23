#!/bin/bash
# Stops the helper. It runs elevated, like the game.
timeout 25 sudo pwsh -NoProfile -File "$(cygpath -w "$(dirname "$0")/stop.ps1")" </dev/null
