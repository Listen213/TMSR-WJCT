#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python - <<'PY'
from pathlib import Path
import zipfile
root=Path.cwd();out=root.parent/"ESWA_LowPower_Benchmark.zip"
files=["run_low_power_benchmark.sh","models/__init__.py","models/tmsr.py","modules/__init__.py","modules/r1_m1/__init__.py","modules/r1_m1/core.py","modules/revision_all/__init__.py","modules/revision_all/protocol.py","modules/revision_all/models.py","modules/revision_all/hardware.py","modules/revision_all/generic_baselines.py","modules/revision_all/uatfsn_reimpl.py","modules/revision_all/lhknet_reimpl.py"]
with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(root/f,"ESWA_LowPower_Benchmark/"+f)
 z.writestr("ESWA_LowPower_Benchmark/requirements.txt","torch\ntorchvision\nnumpy\nscipy\nscikit-learn\n")
print(out)
PY
