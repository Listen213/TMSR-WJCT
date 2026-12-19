#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
tail -f logs/Wolfset_PaperSuite_all.log
