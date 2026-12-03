"""Read an STM fit's per-iteration Σ trajectory and recover each iteration's M-step target.

Exp 0178 (free Σ diagonal) ended with its largest variance still rising (1.1 -> 14.6
over 300 iterations). Three explanations predict different things about the
*target* the M-step proposes each iteration, before the SVI blend:

    Σ_t = (1 - ρ_t) Σ_{t-1} + ρ_t Σ̂_t     =>     Σ̂_t = Σ_{t-1} + (Σ_t - Σ_{t-1}) / ρ_t

with ρ_t = (τ0 + t)^(-κ), the same schedule the fit used (iterations are 1-based).
- minibatch noise: Σ̂ scatters around a flat level, and Σ sits near that level;
- slow convergence to a real variance: Σ̂ is flat but above Σ, which is closing in;
- a ratchet (variance and β sharpening each other): Σ̂ itself keeps rising.

It also reports, per iteration, the smallest eigenvalue of Σ over each group's allowed
set (the free background topics plus the group's block): the prior a document of that
group gets. The iteration log's Σ_eig is over the whole Σ, which a gated fit's per-pair
M-step never meant to be positive definite (spark-vi #19; exps 0179/0180).

Every saved iteration carries the full Σ (OnlineSTM.iteration_diagnostics), so this
needs only the run directory. A block absent from a minibatch skips the blend (its Σ̂
is then reported equal to Σ_{t-1}); at the sampling rates used here every block is in
every minibatch. Output is aggregate (per-topic variances, quantiles, counts): no
document-level data.

    python3 analysis/cloud/stm_sigma_trajectory.py <run_dir> [<run_dir> ...] \
        [--tau0 256] [--kappa 0.7] [--window 25] [--top 6]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def rho(t: np.ndarray, tau0: float, kappa: float) -> np.ndarray:
    return (tau0 + t) ** (-kappa)


def recover_targets(diag: np.ndarray, tau0: float, kappa: float, first_iter: int = 1) -> np.ndarray:
    """(T, K) per-iteration Σ diagonals, the first at iteration `first_iter`, -> (T-1, K)
    M-step targets for the iterations after it."""
    t = np.arange(first_iter + 1, first_iter + diag.shape[0], dtype=np.float64)
    r = rho(t, tau0, kappa)[:, None]
    return diag[:-1] + (diag[1:] - diag[:-1]) / r


def window_stats(x: np.ndarray, w: int) -> list[tuple[int, float, float]]:
    """(last iteration of window, mean, sd) over consecutive windows of w rows."""
    out = []
    for s in range(0, len(x) - w + 1, w):
        seg = x[s:s + w]
        out.append((s + w, float(seg.mean()), float(seg.std(ddof=1)) if w > 1 else 0.0))
    return out


def allowed_set_eigs(S: np.ndarray, labels: np.ndarray, ref: int | None
                     ) -> tuple[list[str], np.ndarray]:
    """(T, K, K) Σ trace -> (groups, (T, G) smallest eigenvalue over each group's allowed
    set). The reference topic (η pinned at 0, not in any prior) is left out."""
    idx = np.arange(len(labels))
    bg = idx[(labels == "background") & (idx != (-1 if ref is None else ref))]
    groups = [g for g in dict.fromkeys(labels.tolist()) if g != "background"]
    out = np.empty((S.shape[0], len(groups)))
    for j, g in enumerate(groups):
        a = np.concatenate([bg, idx[labels == g]])
        out[:, j] = np.linalg.eigvalsh(S[:, a[:, None], a[None, :]])[:, 0]
    return groups, out


def topic_shape(lam_row: np.ndarray) -> tuple[float, float]:
    b = lam_row / max(float(lam_row.sum()), 1e-300)
    return float(b.max()), float(np.exp(-(b * np.log(b + 1e-300)).sum()))


def report(run_dir: Path, tau0: float, kappa: float, w: int, top: int) -> None:
    from spark_vi.io import load_result

    res = load_result(run_dir)
    traces = res.diagnostic_traces or {}
    if "Sigma" not in traces:
        print(f"# {run_dir.name}: no Sigma trace saved"); return
    S = np.stack([np.asarray(s, dtype=np.float64) for s in traces["Sigma"]])
    diag = np.einsum("tkk->tk", S)                       # (T, K)
    T, K = diag.shape
    # A resumed fit keeps its traces; if a trace is shorter than the iteration count,
    # it covers the last T iterations, and the schedule must be read at those.
    first_iter = int(res.n_iterations) - T + 1 if int(res.n_iterations) >= T else 1
    labels = traces.get("topic_block_labels")
    labels = (np.asarray(labels[-1], dtype=object) if labels is not None
              else np.array(["all"] * K, dtype=object))
    groups = list(dict.fromkeys(labels.tolist()))
    lam = np.asarray(res.global_params["lambda"], dtype=np.float64)

    print(f"# {run_dir.name}: {res.n_iterations} iterations (Σ trace from iteration {first_iter}), "
          f"K={K}, schedule tau0={tau0} kappa={kappa}")
    elbo = np.asarray(res.elbo_trace, dtype=np.float64)
    print("  ELBO window means: " + ", ".join(
        f"{e}:{m:.4g}" for e, m, _ in window_stats(elbo, max(w, 1) * 2)))

    if "background" in labels.tolist():
        hard = (res.metadata or {}).get("stm_hardening", {}) or {}
        ref = (hard.get("reference_index", 0) if hard.get("reference_topic") else None)
        gs, ev = allowed_set_eigs(S, labels, ref)
        print(f"  allowed-set Σ smallest eigenvalue (reference {ref}; gated_sigma "
              f"{hard.get('gated_sigma', 'pairwise (before 0.2.0)')}):")
        for j, g in enumerate(gs):
            e = ev[:, j]; neg = np.flatnonzero(e <= 0)
            first = f", first at iteration {first_iter + int(neg[0])}" if neg.size else ""
            print(f"    {g}: min {e.min():.4g} (iteration {first_iter + int(e.argmin())}), "
                  f"final {e[-1]:.4g}; {neg.size}/{e.size} iterations <= 0{first}")
        end = first_iter + T - 1
        marks = sorted({x for x in (1, 10, 25, 50, 100, 150, 200, 300, end)
                        if first_iter <= x <= end})
        print("    by iteration: " + "; ".join(
            f"{it}: " + ",".join(f"{ev[it - first_iter, j]:.3g}" for j in range(len(gs)))
            for it in marks))

    print("  Σ_ii by block (median / p90 / max; #>5, #>10) at iterations:")
    last_it = first_iter + T - 1
    for it in sorted({x for x in (1, 50, 100, 200, 300, 400, 500, 600, last_it)
                      if first_iter <= x <= last_it}):
        bits = []
        for g in groups:
            v = diag[it - first_iter, labels == g]
            bits.append(f"{g}[{np.median(v):.3g}/{np.quantile(v, .9):.3g}/{v.max():.3g}; "
                        f"{int((v > 5).sum())},{int((v > 10).sum())} of {v.size}]")
        print(f"    it {it}: " + "  ".join(bits))

    if T < 3:
        return
    tgt = recover_targets(diag, tau0, kappa, first_iter)  # rows = iterations first_iter+1..last
    order = np.argsort(-diag[-1])[:top]
    print(f"  top {top} topics by final variance: windowed M-step target Σ̂ "
          f"(mean±sd over {w} iters) vs Σ at the window end")
    for k in order:
        peak, ess = topic_shape(lam[k])
        ws = window_stats(tgt[:, k], w)
        last = ws[-4:] if len(ws) >= 4 else ws
        cells = ", ".join(f"{first_iter + e}: Σ̂ {m:.3g}±{sd:.2g} Σ {diag[e, k]:.3g}"
                          for e, m, sd in last)
        # Trend of the target over the last 100 iterations, against its noise.
        tail = tgt[-min(100, len(tgt)):, k]
        x = np.arange(len(tail), dtype=np.float64)
        slope = float(np.polyfit(x, tail, 1)[0]) * 100.0          # per 100 iterations
        sd = float(tail.std(ddof=1))
        se = sd / np.sqrt(max(np.sum((x - x.mean()) ** 2), 1e-300)) * 100.0
        print(f"    topic {k} [{labels[k]}] peak {peak:.3f} ess {ess:.0f}: {cells}")
        print(f"      target over the last {len(tail)} iters: mean {tail.mean():.3g}, "
              f"sd {sd:.3g}, slope {slope:+.3g} per 100 iters (se {se:.2g}); "
              f"final Σ / target mean {diag[-1, k] / max(tail.mean(), 1e-300):.2f}")

    # The whole diagonal: how many topics' targets still trend up, by block.
    tail = tgt[-min(100, len(tgt)):]
    x = np.arange(len(tail), dtype=np.float64)
    slopes = np.polyfit(x, tail, 1)[0] * 100.0
    sds = tail.std(axis=0, ddof=1)
    ses = sds / np.sqrt(np.sum((x - x.mean()) ** 2)) * 100.0
    means = tail.mean(axis=0)
    # Significant AND material: a pinned diagonal has zero noise, so 3 se alone would
    # flag a 1e-17 slope; require at least 1% of the target's level per 100 iterations.
    rising = (slopes > 3 * ses) & (slopes > 0.01 * np.abs(means))
    print("  topics whose target rises over the last 100 iters (slope > 3 se and > 1% of "
          "level per 100), by block: "
          + ", ".join(f"{g} {int(rising[labels == g].sum())}/{int((labels == g).sum())}"
                      for g in groups))
    print("  median target slope per 100 iters / median target level, by block: "
          + ", ".join(f"{g} {np.median(slopes[labels == g]):+.3g} / "
                      f"{np.median(means[labels == g]):.3g}" for g in groups))
    print(f"  median target sd / median target mean over the last 100 iters "
          f"(minibatch noise): {np.median(sds) / max(np.median(tail.mean(axis=0)), 1e-300):.3f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--tau0", type=float, default=256.0)
    ap.add_argument("--kappa", type=float, default=0.7)
    ap.add_argument("--window", type=int, default=25)
    ap.add_argument("--top", type=int, default=6)
    a = ap.parse_args(argv)
    for d in a.run_dirs:
        report(d, a.tau0, a.kappa, a.window, a.top)
    return 0


if __name__ == "__main__":
    sys.exit(main())
