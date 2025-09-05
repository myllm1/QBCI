import numpy as np
from qbci.mapping import rgb_to_bloch, bloch_to_rgb

def test_white_roundtrip():
    r, rho, u = rgb_to_bloch(1,1,1)
    c = bloch_to_rgb(r)
    assert np.allclose(c,[1,1,1],atol=1e-6)
