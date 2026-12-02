"""Read an STM fit's per-iteration Σ trajectory and recover each iteration's M-step target.

Exp 0178 (free Σ diagonal) ended with its largest variance still rising (1.1 -> 14.6
over 300 iterations). Three explanations predict different things about the
*target* the M-step proposes each iteration, before the SVI blend:

    Σ_t = (1 - ρ_t) Σ_{t-1} + ρ_t Σ̂_t     =>     Σ̂_t = Σ_{t-1} + (Σ_t - Σ_{t-1}) / ρ_t

with ρ_t = (τ0 + t)^(-κ), the same schedule the fit used (iterations are 1-based).
- minibatch noise: Σ̂ scatters around a flat level, and Σ sits near that level;
- slow convergence to a real variance: Σ̂ is flat but above Σ, which is closing in;
- a ratchet (variance and β sharpening each other): Σ̂ itself keeps rising.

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


def recover_targets(diag: np.ndarray, tau0: float, kappa: float) -> np.ndarray:
    """(T, K) per-iteration Σ diagonals -> (T-1, K) M-step targets for iters 2..T."""
    t = np.arange(2, diag.shape[0] + 1, dtype=np.float64)
    r = rho(t, tau0, kappa)[:, None]
    return diag[:-1] + (diag[1:] - diag[:-1]) / r


def window_stats(x: np.ndarray, w: int) -> list[tuple[int, float, float]]:
    """(last iteration of window, mean, sd) over consecutive windows of w rows."""
    out = []
    for s in range(0, len(x) - w + 1, w):
        seg = x[s:s + w]
        out.append((s + w, float(seg.mean()), float(seg.std(ddof=1)) if w > 1 else 0.0))
    return out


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
    labels = traces.get("topic_block_labels")
    labels = (np.asarray(labels[-1], dtype=object) if labels is not None
              else np.array(["all"] * K, dtype=object))
    groups = list(dict.fromkeys(labels.tolist()))
    lam = np.asarray(res.global_params["lambda"], dtype=np.float64)

    print(f"# {run_dir.name}: {T} iterations, K={K}, schedule tau0={tau0} kappa={kappa}")
    elbo = np.asarray(res.elbo_trace, dtype=np.float64)
    print("  ELBO window means: " + ", ".join(
        f"{e}:{m:.4g}" for e, m, _ in window_stats(elbo, max(w, 1) * 2)))

    print("  Σ_ii by block (median / p90 / max; #>5, #>10) at iterations:")
    for it in sorted({min(x, T) for x in (1, 50, 100, 200, 300, T)}):
        bits = []
        for g in groups:
            v = diag[it - 1, labels == g]
            bits.append(f"{g}[{np.median(v):.3g}/{np.quantile(v, .9):.3g}/{v.max():.3g}; "
                        f"{int((v > 5).sum())},{int((v > 10).sum())} of {v.size}]")
        print(f"    it {it}: " + "  ".join(bits))

    if T < 3:
        return
    tgt = recover_targets(diag, tau0, kappa)             # rows = iterations 2..T
    order = np.argsort(-diag[-1])[:top]
    print(f"  top {top} topics by final variance: windowed M-step target Σ̂ "
          f"(mean±sd over {w} iters) vs Σ at the window end")
    for k in order:
        peak, ess = topic_shape(lam[k])
        ws = window_stats(tgt[:, k], w)
        last = ws[-4:] if len(ws) >= 4 else ws
        cells = ", ".join(f"{e + 1}: Σ̂ {m:.3g}±{sd:.2g} Σ {diag[e, k]:.3g}"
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
    rising = slopes > 3 * ses
    print("  topics whose target rises over the last 100 iters (slope > 3 se), by block: "
          + ", ".join(f"{g} {int(rising[labels == g].sum())}/{int((labels == g).sum())}"
                      for g in groups))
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
