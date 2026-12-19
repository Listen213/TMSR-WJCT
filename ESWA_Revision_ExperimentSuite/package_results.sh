#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tag="${1:-official10}"
python - "$tag" <<'PY'
import sys, pathlib, zipfile
tag=sys.argv[1]
if not all(c.isalnum() or c in '_-' for c in tag):raise SystemExit('invalid tag')
out=pathlib.Path.cwd().parent/f'ESWA_Revision_R1_M1_RESULTS_{tag}.zip'
report_root=pathlib.Path('reports/r1_m1')/tag
if not ((report_root/'summary_all.json').is_file() or ((report_root/'summary_trajectory.json').is_file() and (report_root/'summary_factorial.json').is_file())):
 raise SystemExit('Full R1-M1 completion not verified. Check logs or run missing phase.')
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
 for base in [pathlib.Path(x)/'r1_m1'/tag for x in ('paper_tables','figures','reports','outputs')]:
  for p in sorted(base.rglob('*')):
   if p.is_file() and p.suffix in ('.csv','.json','.pdf','.png','.npz'):
    z.write(p,p.as_posix())
print(out)
PY
