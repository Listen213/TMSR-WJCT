#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tag="${1:-revision_v1}"
if [[ -f logs/revision_all.pid ]]; then ps -p "$(cat logs/revision_all.pid)" -o pid,etime,args || true; fi
python - "$tag" <<'PY'
import json,sys,pathlib,collections
p=pathlib.Path("reports/revision_all")/sys.argv[1]/"jobs.json"
if p.exists():
 q=json.loads(p.read_text());print(dict(collections.Counter(v["state"] for v in q.values())))
 for k,v in q.items():
  if v["state"]=="failed":print("FAILED",k,v.get("error",""))
else:print("No job report yet")
p=p.parent/"last_run.json"
if p.exists():print(p.read_text())
PY
if [[ -f logs/revision_all_background.log ]]; then tail -n 15 logs/revision_all_background.log;fi
