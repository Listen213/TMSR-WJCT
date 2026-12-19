#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
tail -f logs/DeepShip_PaperSuite_all.log
