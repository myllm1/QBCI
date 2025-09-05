import math, numpy as np
from typing import List, Dict

def estimate_expectation(counts_list: List[Dict[str,int]]):
    c0 = sum(c.get('0', 0) for c in counts_list)
    c1 = sum(c.get('1', 0) for c in counts_list)
    shots = c0 + c1
    return (c0 - c1)/shots if shots > 0 else 0.0

def reconstruct_rgb(ex: float, ey: float, ez: float, alpha: float = 1.0, beta: float = 0.0):
    rhat = np.array([ex, ey, ez], dtype=float)
    rmag = float(np.linalg.norm(rhat))
    rho = max(min((rmag - beta)/max(alpha,1e-12), 1.0), 0.0)
    u = np.array([0,0,1.0]) if rmag == 0 else rhat / rmag
    c = rho * math.sqrt(3.0) * u
    return np.clip(c, 0.0, 1.0), rho, rhat

def fidelity_bloch(r, s):
    r = np.asarray(r, float); s = np.asarray(s, float)
    r2, s2 = float(np.dot(r,r)), float(np.dot(s,s))
    inner = float(np.dot(r,s))
    val = 0.5 * (1.0 + inner + math.sqrt(max(0,1-r2))*math.sqrt(max(0,1-s2)))
    return max(min(val, 1.0), 0.0)

def mse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(((a-b)**2).mean())
