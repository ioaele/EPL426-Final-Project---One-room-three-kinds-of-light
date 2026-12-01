import math
import numpy as np
from numba import njit

from . import lights as Li
from . import materials as Mat
from .shading import EPS_PREVIEW, light_direction, unit


def projVerts(pts, mShw, offset, n):
    ones=np.ones((len(pts), 1), dtype=np.float64)
    ptsH=np.hstack([pts, ones])
    projH=np.matmul(ptsH, mShw.T)
    ww=projH[:, 3:4]
    if(np.abs(ww)>1e-12):
        w=ww
    else:
        w=1.0
    a=(projH[:, :3]/w) + offset*n
    return a

def projectedShadow(v0, v1, v2, lightR, planeN, planeD, offset=1e-3):
    n=np.asarray(planeN, dtype=np.float64).reshape(3)
    n= n/np.linalg.norm(n)
    d=float(planeD)
    
    liType=int(lightR[Li.TYPE])
    if(liType==Li.DIRECTIONAL):
        liDir=lightR[Li.DIRECTION:Li.DIRECTION+3]
        liHom=np.asarray([liDir, liDir, liDir, 0.0], dtype=np.float64)
    else:
        liPos=lightR[Li.POSITION:Li.POSITION+3]
        liHom=np.asarray([liPos, liPos, liPos, 1.0], dtype=np.float64)
    
    pPl=np.array([n, n, n, d], dtype=np.float64)
    nl=float(np.dot(pPl, liHom))
    if(abs(nl)<1e-12):
        empty=np.zeros((0, 3), dtype=np.float64)
        return empty.copy(), empty.copy(), empty.copy(), np.zeros((len(v0),), dtype=bool)
    
    mShaw=nl*np.eye(4, dtype=np.float64)-np.outer(liHom, pPl)
    h0= v0 @ n + d
    h1= v1 @ n + d
    h2= v2 @ n + d
    valid=(h0>1e-5) & (h1>1e-5) & (h2>1e-5)
    if(liType!=Li.DIRECTIONAL):
        lightH=float(np.dot(liHom[:3], n)+d)
        valid=valid & (h0<lightH) & (h1<lightH) & (h2<lightH)
    
    sv0=projVerts(v0[valid], mShaw, offset, n)
    sv1=projVerts(v1[valid], mShaw, offset, n)
    sv2=projVerts(v2[valid], mShaw, offset, n)
    
    return sv0, sv1, sv2, valid