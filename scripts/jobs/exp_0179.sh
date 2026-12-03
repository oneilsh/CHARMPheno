#!/usr/bin/env bash
# Exps 0179 + 0180 job (docs/experiments/0179-*.md): the gated STM on 1 person in 4 of
# population_glp1, 150 iterations, free Sigma, with the factored gated Sigma M-step
# (0179) then the per-pair one (0180), and the pre-registered reads. Run from the repo
# root on the cluster with RUNS_DIR exported (the workspace runs/) and the workspace
# env sourced (WORKSPACE_CDR, GOOGLE_CLOUD_PROJECT).
set -o pipefail
: "${RUNS_DIR:?export RUNS_DIR=<the workspace mount>/runs first}"
export RUNS_DIR
export PYTHONPATH="$PWD:$PWD/spark-vi:$PWD/charmpheno:$PWD/analysis/cloud"
SPARK="DGR_SPARK_CONF=spark.eventLog.enabled=false"
echo "### spark-vi vendored from: $(head -1 spark-vi/VENDORED_FROM)"

for ID in 179 180; do
  if ls -d "$RUNS_DIR"/0$ID-* > /dev/null 2>&1 && grep -q "iter 150/150" "$RUNS_DIR"/0$ID-*/*.md 2>/dev/null; then
    echo "### fit $ID already done, skipping"; continue
  fi
  echo "### fit $ID"
  make -C analysis/cloud exp ID=$ID $SPARK || { echo "FAILED: fit $ID"; exit 1; }
done

echo "### allowed-set eigenvalues and Sigma trajectory (pre-registered criteria in docs/experiments/0179-*.md)"
python3 analysis/cloud/stm_sigma_trajectory.py "$RUNS_DIR"/0179-* "$RUNS_DIR"/0180-* --window 25 --top 4

echo "### iteration-log reads"
python3 - "$RUNS_DIR" <<'PY'
import glob, re, statistics, sys
runs = sys.argv[1]
ITER = re.compile(r"iter (\d+)/(\d+): ELBO=([-+0-9.eE]+|nan), .*?, ([0-9.]+)s")
VAR = re.compile(r"Σ_var\[min=(\S+) max=(\S+)\] Σ_eig\[min=(\S+) max=(\S+)\], Σλ_k\[min=(\S+) max=(\S+)\]")
CONC = re.compile(r"concentration readout: top_mass p50=(\S+) eff_topics p50=(\S+)")
def read(d):
    it, var, conc, fg = {}, {}, None, {}
    cur = None
    for f in sorted(glob.glob(d + "/*.md")):
        for line in open(f, errors="replace"):
            m = ITER.search(line)
            if m:
                cur = int(m.group(1)); it[cur] = (float(m.group(3)), float(m.group(4))); continue
            m = VAR.search(line)
            if m and cur is not None:
                var[cur] = [float(x) for x in m.groups()]
                fg[cur] = line.strip()[-160:]
            m = CONC.search(line)
            if m: conc = m.groups()
    return it, var, conc, fg
for d in sorted(glob.glob(runs + "/0179-*")) + sorted(glob.glob(runs + "/0180-*")):
    if not glob.glob(d + "/*.md"): continue
    it, var, conc, fg = read(d)
    if not it: print(d.split("/")[-1], ": no iteration lines"); continue
    last = max(it)
    el = [it[i][0] for i in sorted(it)[-20:]]
    sv = [var[i][1] for i in sorted(var)[-50:]] or [float("nan")]
    print(f"# {d.split('/')[-1]}: iters {last}, ELBO mean(last 20) {statistics.mean(el):.4g}, "
          f"s/iter median {statistics.median(v[1] for v in it.values()):.1f}")
    if var:
        k = max(var)
        print(f"  Σ_var max: last {var[k][1]:.3g}, max over last 50 {max(sv):.3g}, "
              f"first of last 50 {sv[0]:.3g}; Σ_eig [{var[k][2]:.3g}, {var[k][3]:.3g}]; "
              f"Σλ_k [{var[k][4]:.3g}, {var[k][5]:.3g}]")
        print(f"  Σ_var max at iters 1,10,50,100,200,300: " + ", ".join(
            f"{var[i][1]:.3g}" for i in (1, 10, 50, 100, 150) if i in var))
        print(f"  last summary tail: {fg[k]}")
    if conc: print(f"  concentration top_mass p50 {conc[0]}, eff_topics p50 {conc[1]}")
PY
echo "### DONE 179/180"
