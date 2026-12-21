"""Fixed higher-rated-side and Elo-400 baselines in white orientation."""
import numpy as np

def higher_rated_side(diff_white):
    d=np.asarray(diff_white,dtype=np.float64)
    return np.where(d>0,0,np.where(d<0,2,1)).astype(np.int8)

def elo400_expected_score(diff_white):
    d=np.asarray(diff_white,dtype=np.float64)
    x=np.log(10)*d/400
    return np.exp(-np.logaddexp(0.,-x))
