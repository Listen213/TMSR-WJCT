#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python - "$@" <<'PY'
import pathlib,sys,json,zipfile,hashlib,datetime
args=sys.argv[1:]
tag=next((a for a in args if not a.startswith("--")),"revision_v1")
if not all(c.isalnum() or c in "_-" for c in tag):raise SystemExit("Invalid tag")
partial="--allow-partial" in args
root=pathlib.Path.cwd();rep=root/"reports/revision_all"/tag
complete=rep/"complete.json"
if not complete.is_file() and not partial:raise SystemExit("No full completion marker; use status_revision.sh. If sending partial logs, add --allow-partial")
if (rep/"jobs.json").exists():
 q=json.loads((rep/"jobs.json").read_text())
 failed=[k for k,v in q.items() if v.get("state")=="failed"]
 if failed and not partial:raise SystemExit(f"Failed jobs: {failed}; use --allow-partial for diagnostics")
suffix="_PARTIAL" if partial else ""
out=root.parent/f"ESWA_Revision_ALL_RESULTS_{tag}{suffix}.zip"
tmp=out.with_suffix(".tmp")
roots=[root/base/"revision_all"/tag for base in ("reports","paper_tables","outputs","figures")]+[root/base/"r1_m1" for base in ("reports","paper_tables","outputs","figures")]+[root/"logs",root/"reports/revision_low_power",root/"docs"]
allowed={".csv",".json",".pdf",".png",".npz",".log",".txt",".md",".yaml"}
seen=set();manifest=[]
with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
 for base in roots:
  for p in sorted(base.rglob("*")):
   if not p.is_file() or p.is_symlink() or p.suffix.lower() not in allowed or "private_cache" in p.parts:continue
   rel=p.relative_to(root).as_posix()
   if rel in seen:continue
   seen.add(rel);z.write(p,rel)
   manifest.append({"path":rel,"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
 z.writestr("PACKAGE_MANIFEST.json",json.dumps({"tag":tag,"partial":partial,"created":datetime.datetime.now().isoformat(),"files":manifest,"low_power_present":(root/"reports/revision_low_power/complete.json").is_file()},indent=2))
tmp.replace(out);print(out, "files=",len(manifest),"size_MiB=",round(out.stat().st_size/2**20,2))
PY
