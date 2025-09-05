import math, numpy as np

SQRT3 = math.sqrt(3.0)
EPS = 1e-12

def rgb_to_bloch(R,G,B):
    n = math.sqrt(R*R + G*G + B*B)
    if n < EPS:
        return (0.0,0.0,0.0), 0.0, (0.0,0.0,1.0)
    u = (R/n, G/n, B/n)
    rho = min(max(n/SQRT3,0.0),1.0)
    r = (rho*u[0], rho*u[1], rho*u[2])
    return r, rho, u

def bloch_to_rgb(r):
    r = np.asarray(r,float)
    rmag = float(np.linalg.norm(r))
    if rmag < EPS: return np.array([0.0,0.0,0.0])
    u = r/rmag
    c = math.sqrt(3.0)*rmag*u
    return np.clip(c,0.0,1.0)
