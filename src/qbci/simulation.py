import json, numpy as np
from numpy.random import default_rng
from .mapping import rgb_to_bloch, bloch_to_rgb

def simulate_color(c, N=200, p=0.0, rng=None):
    rng = default_rng() if rng is None else rng
    (rx,ry,rz), rho, u = rgb_to_bloch(*c)
    rx,ry,rz = (1-p)*rx, (1-p)*ry, (1-p)*rz
    def sample_e(e):
        p0 = (1+e)/2
        s0 = rng.binomial(N, max(min(p0,1.0),0.0))
        return (s0 - (N-s0))/N
    ex,ey,ez = sample_e(rx), sample_e(ry), sample_e(rz)
    return dict(ex=ex,ey=ey,ez=ez)

if __name__ == "__main__":
    colors = [(1,1,1),(0.5,0.5,0.5),(1,0,0)]
    out = [simulate_color(c) for c in colors]
    with open("results.json","w") as f: json.dump(out,f,indent=2)
    print("Wrote results.json")
