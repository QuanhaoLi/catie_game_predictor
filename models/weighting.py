"""Target-rating sample weights shared by training and data audits."""
import numpy as np

MODES=("uniform","linear","exp","cut2300")

def weights(r,mode):
    r=np.asarray(r,dtype=np.float64)
    if mode=="uniform": return np.ones_like(r)
    if mode=="linear": return r/2000
    if mode=="exp": return np.exp2((r-2000)/500)
    if mode=="cut2300": return (r>=2300).astype(float)
    raise ValueError(mode)
