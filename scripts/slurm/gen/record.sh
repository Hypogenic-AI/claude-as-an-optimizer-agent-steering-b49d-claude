#!/bin/bash
# usage: scripts/slurm/gen/record.sh JOB_ID "<description>" <script>  -> writes dsi-slurm-artifacts/JOB_ID/job.json (per-task states)
J=$1; DESC=$2; SCRIPT=$3; D=dsi-slurm-artifacts/$J; mkdir -p $D
L=$(sacct -j $J --format=JobID,State,ExitCode -P -n -X)
ST=$(echo "$L" | cut -d'|' -f2 | sort | uniq -c | tr '\n' ';')
ALL_OK=$(echo "$L" | cut -d'|' -f2 | grep -vc COMPLETED || true)
STATUS=$([ "$ALL_OK" = "0" ] && echo completed || echo failed)
SUB=$(python3 -c "import json;print(json.load(open('$D/submit.json'))['submitted_at_utc'])" 2>/dev/null || echo unknown)
python3 - "$J" "$STATUS" "$ST" "$SCRIPT" "$DESC" "$SUB" "$L" > $D/job.json <<'PY'
import json, sys, datetime
j, status, st, script, desc, sub, lines = sys.argv[1:8]
tasks = [dict(zip(("job", "state", "exit_code"), l.split("|"))) for l in lines.strip().splitlines()]
print(json.dumps(dict(job_id=j, status=status, slurm_state=st, exit_code=";".join(t["exit_code"] for t in tasks), script=script,
                      description=desc, submitted_at_utc=sub, tasks=tasks,
                      recorded_at_utc=datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")), indent=1))
PY
cat $D/job.json | head -5
