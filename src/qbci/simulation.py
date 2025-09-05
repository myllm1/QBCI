import csv, json, argparse, numpy as np
from numpy.random import default_rng
from .mapping import rgb_to_bloch
from .decoding import reconstruct_rgb, fidelity_bloch, mse

def simulate_color(c, N=200, p=0.0, rng=None):
    rng = default_rng(12345) if rng is None else rng
    (rx,ry,rz), rho, u = rgb_to_bloch(*c)
    # depolarizing noise shrinks Bloch vector
    rx,ry,rz = (1-p)*rx, (1-p)*ry, (1-p)*rz
    # sample expectations with N shots per basis
    def sample_e(e):
        p0 = (1+e)/2
        s0 = rng.binomial(N, max(min(p0,1.0),0.0))
        return (s0 - (N - s0))/N
    ex, ey, ez = sample_e(rx), sample_e(ry), sample_e(rz)
    # uncalibrated reconstruction
    crec, rho_hat, rhat = reconstruct_rgb(ex,ey,ez, 1.0, 0.0)
    F = fidelity_bloch([rx,ry,rz], rhat)
    return {
        "ex":ex, "ey":ey, "ez":ez,
        "rgb_rec": crec.tolist(),
        "rho_hat": float(rho_hat),
        "bloch_true": [rx,ry,rz],
        "bloch_hat": rhat.tolist(),
        "fidelity": F,
        "mse_rgb": mse(c, crec)
    }

def main_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=200)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--colors", type=str, default="examples/colors.csv")
    ap.add_argument("--out", type=str, default="results_sim.json")
    args = ap.parse_args()

    colors = []
    with open(args.colors, "r", newline="") as f:
        for line in f:
            R,G,B = line.strip().split(",")
            colors.append((float(R), float(G), float(B)))

    rng = default_rng(12345)
    out = []
    for c in colors:
        out.append(simulate_color(c, N=args.shots, p=args.noise, rng=rng))

    with open(args.out, "w") as f:
        json.dump({"shots": args.shots, "noise": args.noise, "results": out}, f, indent=2)
    print(f"Wrote {args.out}")
