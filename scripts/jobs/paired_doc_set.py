#!/usr/bin/env python3
"""Paired-run document-set check: did two fits see the same documents?

Reads, for each run directory, the training-document count from the fit log
(`[dag-gated-lda] node set: N docs`) and the test-person count from the readout's
`stacked: max_c P_stack(c)` detection line (`(N persons)`). Aggregate counts only.

    paired_doc_set.py BASE_DIR BASE_LABEL NEW_DIR NEW_LABEL {match|report}

`match`: print `DOCUMENT SET: MATCHES <base>` or `DIFFERS FROM <base>` (exit 0 either
way; the verdict is the line). `report`: print the change; a difference is expected
(the eligibility rule's own effect). A count that cannot be found prints MISSING and
the verdict is `INCOMPLETE` (never DIFFERS): run it after the readouts have written
`readout_log.md`, since the test-person count exists only then. The readout's LAST
stacked detection line is read (the log is append-only), like the fit log's.
"""
import re
import sys
from pathlib import Path

FIT_LOGS = ("fit_job_log.md", "job_log.md", "driver_log.md", "summary.md")
NODE_SET = re.compile(r"\[dag-gated-lda\] node set: (\d+) docs")
DETECTION = re.compile(r"stacked: max_c P_stack\(c\).*\((\d+) persons?\)")


def _find(run, names, pattern, last):
    for name in names:
        path = Path(run) / name
        if not path.is_file():
            continue
        hits = pattern.findall(path.read_text(errors="replace"))
        if hits:
            return int(hits[-1] if last else hits[0])
    return None


def counts(run):
    return (_find(run, FIT_LOGS, NODE_SET, last=True),
            _find(run, ("readout_log.md",), DETECTION, last=True))


def main(argv):
    base_dir, base_label, new_dir, new_label, mode = argv
    b, n = counts(base_dir), counts(new_dir)
    show = lambda v: "MISSING" if v is None else f"{v:,}"
    print(f"{'':<34} {base_label:>12} {new_label:>12} {'change':>10}")
    for name, x, y in (("fit documents (node set)", b[0], n[0]),
                       ("test persons (stacked detection)", b[1], n[1])):
        delta = "n/a" if x is None or y is None else f"{y - x:+,}"
        print(f"{name:<34} {show(x):>12} {show(y):>12} {delta:>10}")
    incomplete = None in b + n
    if incomplete:
        print(f"DOCUMENT SET: INCOMPLETE vs {base_label} (a count is MISSING; "
              "run after the readouts have written readout_log.md)")
    elif mode == "match":
        print(f"DOCUMENT SET: {'MATCHES' if b == n else 'DIFFERS FROM'} {base_label}")
    else:
        print(f"Document set change vs {base_label} is the eligibility rule's own effect.")


if __name__ == "__main__":
    main(sys.argv[1:])
