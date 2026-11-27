#!/bin/bash
# usage: scripts/slurm/record.sh <JOB_ID>  -> writes dsi-slurm-artifacts/<JOB_ID>/job.json from sacct (array-aware)
set -euo pipefail
J="$1"; D="dsi-slurm-artifacts/$J"; S=$(python3 -c "import json;print(json.load(open('$D/submit.json'))['script'])")
DESC=$(python3 -c "import json;print(json.load(open('$D/submit.json'))['description'])"); SUB=$(python3 -c "import json;print(json.load(open('$D/submit.json'))['submitted_at_utc'])")
LINES=$(sacct -j "$J" --format=JobID,State,ExitCode -P -n | grep -v '\.' || true)
python3 - "$J" "$S" "$DESC" "$SUB" "$LINES" > "$D/job.json" <<'PY'
import json, sys, datetime
j, s, d, sub, lines = sys.argv[1:6]
tasks = [dict(zip(["job_id", "slurm_state", "exit_code"], l.split("|"))) for l in lines.strip().splitlines() if l]
st = sorted({t["slurm_state"] for t in tasks}) or ["UNKNOWN"]
m = {"COMPLETED": "completed", "FAILED": "failed", "TIMEOUT": "timeout", "PREEMPTED": "preempted", "OUT_OF_MEMORY": "failed", "NODE_FAIL": "failed"}
status = m.get(st[0], "cancelled" if st[0].startswith("CANCELLED") else "unknown") if len(st) == 1 else "mixed:" + ",".join(st)
print(json.dumps(dict(job_id=j, status=status, slurm_state=",".join(st), exit_code=",".join(sorted({t["exit_code"] for t in tasks})),
                      script=s, description=d, submitted_at_utc=sub, tasks=tasks,
                      recorded_at_utc=datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")), indent=1))
PY
cat "$D/job.json"
