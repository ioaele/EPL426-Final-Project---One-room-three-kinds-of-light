import math
import numpy as np
from numba import njit

from . import lights as Li
from . import materials as Mat
from .bvh_walk import bvh_any_hit
from .shading import EPS_PREVIEW, light_direction, unit
from .vecmath import dot3
from .intersections import brute_force_any_hit



def projVerts(pts, mShw, offset, n):
    ones=np.ones((len(pts), 1), dtype=np.float64)
    ptsH=np.hstack([pts, ones])
    projH=np.matmul(ptsH, mShw.T)
    ww=projH[:, 3:4]
    w=np.where(np.abs(ww)>1e-12, ww, 1.0)
    
    a=(projH[:, :3]/w) + offset*n
    return a

def projectedShadow(v0, v1, v2, lightR, planeN, planeD, offset=1e-3):
    n=np.asarray(planeN, dtype=np.float64).reshape(3)
    n= n/np.linalg.norm(n)
    d=float(planeD)
    
    liType=int(lightR[Li.TYPE])
    if(liType==Li.DIRECTIONAL):
        liDir=lightR[Li.DIRECTION:Li.DIRECTION+3]
        liHom=np.asarray([liDir[0], liDir[1], liDir[2], 0.0], dtype=np.float64)
    else:
        liPos=lightR[Li.POSITION:Li.POSITION+3]
        liHom=np.asarray([liPos[0], liPos[1], liPos[2], 1.0], dtype=np.float64)
    
    pPl=np.array([n[0], n[1], n[2], d], dtype=np.float64)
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

#######
  
def lightCam(lightR, scMin, scMax):
    liType=int(lightR[Li.TYPE])
    cntr=0.5*(scMin + scMax)
    rad=(float(np.linalg.norm(scMax-scMin))*0.5)+1e-3
    
    if(liType==Li.DIRECTIONAL):
        toLi=lightR[Li.DIRECTION:Li.DIRECTION+3]
        fwd=(-toLi)/np.linalg.norm(toLi)
        cop=cntr-(fwd*(rad*2.0))

        upRef=np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if(abs(np.dot(fwd, upRef))>0.99):
            upRef=np.array([0.0, 0.0, 1.0], dtype=np.float64)
        
        u=np.cross(fwd, upRef)
        u=u/np.linalg.norm(u)
        v=np.cross(u, fwd)
        corns=np.array([
            [scMin[0], scMin[1], scMin[2]],
            [scMax[0], scMin[1], scMin[2]],
            [scMin[0], scMax[1], scMin[2]],
            [scMax[0], scMax[1], scMin[2]],
            [scMin[0], scMin[1], scMax[2]],
            [scMax[0], scMin[1], scMax[2]],
            [scMin[0], scMax[1], scMax[2]],
            [scMax[0], scMax[1], scMax[2]],
        ], dtype=np.float64)
        rel=corns-cop
        us=rel@u
        vs=rel@v
        pad=0.05*max(float(us.max()-us.min()), float(vs.max()-vs.min()), 1e-3)
        return cop, u, v, fwd, float(us.min()-pad), float(us.max()+pad), float(vs.min()-pad), float(vs.max()+pad), 1
    
    cop=lightR[Li.POSITION:Li.POSITION+3].copy()
    if(liType==Li.SPOT):
        fwd=lightR[Li.DIRECTION:Li.DIRECTION+3].copy()
        fwd=fwd/np.linalg.norm(fwd)
        cosCut=float(lightR[Li.COS_CUTOFF])
        halfAng=math.acos(max(-0.999, min(0.999, cosCut))) if cosCut > 0.0 else math.radians(60.0)
        halfAng=min(halfAng, math.radians(85.0))
    else:
        toCen=cntr-cop
        dist=float(np.linalg.norm(toCen))
        if(dist>1e-9):
            fwd=toCen/dist
        else:
            fwd=np.array([0.0, -1.0, 0.0], dtype=np.float64)
        halfAng=math.atan(rad/max(dist, rad*0.5))
        halfAng=max(math.radians(25.0), min(halfAng, math.radians(80.0)))
    
    upRef=np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if(abs(np.dot(fwd, upRef))>0.99):
        upRef=np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u=np.cross(fwd, upRef)
    u=u/np.linalg.norm(u)
    v=np.cross(u, fwd)

    tHa=math.tan(halfAng)
    return cop, u, v, fwd, -tHa, tHa, -tHa, tHa, 0

@njit(cache=True)
def edgeFn(ax, ay, bx, by, px, py):
    return (px-ax)*(by-ay) - (py-ay)*(bx-ax)

@njit(cache=True)
def rastDepthMap(v0, v1, v2, matIds, mats, cop, u, v, fwd, umin, umax, vmin, vmax, ortho, mapSize, near=1e-3):
    depMap=np.full((mapSize, mapSize), np.inf, dtype=np.float64)
    for t in range(v0.shape[0]):
        if(mats[matIds[t], Mat.ALPHA]<1.0):
            continue
        r0=v0[t]-cop
        r1=v1[t]-cop
        r2=v2[t]-cop
        x0=dot3(r0, u)
        y0=dot3(r0, v)
        z0=dot3(r0, fwd)
        x1=dot3(r1, u)
        y1=dot3(r1, v)
        z1=dot3(r1, fwd)
        x2=dot3(r2, u)
        y2=dot3(r2, v)
        z2=dot3(r2, fwd)
        if(z0<=near or z1<=near or z2<=near):
            continue
        if(ortho==1):
            xp0=x0
            yp0=y0
            xp1=x1
            yp1=y1
            xp2=x2
            yp2=y2
        else:
            xp0=x0/z0
            yp0=y0/z0
            xp1=x1/z1
            yp1=y1/z1
            xp2=x2/z2
            yp2=y2/z2
        sx0=((xp0-umin)/(umax-umin))*mapSize
        sy0=((vmax-yp0)/(vmax-vmin))*mapSize
        sx1=((xp1-umin)/(umax-umin))*mapSize
        sy1=((vmax-yp1)/(vmax-vmin))*mapSize
        sx2=((xp2-umin)/(umax-umin))*mapSize
        sy2=((vmax-yp2)/(vmax-vmin))*mapSize

        xMin=max(0, int(np.floor(min(sx0, min(sx1, sx2)))))
        xMax=min(mapSize-1, int(np.ceil(max(sx0, max(sx1, sx2)))))
        yMin=max(0, int(np.floor(min(sy0, min(sy1, sy2)))))
        yMax=min(mapSize-1, int(np.ceil(max(sy0, max(sy1, sy2)))))

        area2=edgeFn(sx0, sy0, sx1, sy1, sx2, sy2)
        if(abs(area2)<1e-12):
            continue
        diaArea2=1.0/area2

        diaZ0=1.0/z0
        diaZ1=1.0/z1
        diaZ2=1.0/z2
        for j in range(yMin, yMax+1):
            py=j+0.5
            for i in range(xMin, xMax+1):
                px=i+0.5
                w0=edgeFn(sx1, sy1, sx2, sy2, px, py)*diaArea2
                w1=edgeFn(sx2, sy2, sx0, sy0, px, py)*diaArea2
                w2=edgeFn(sx0, sy0, sx1, sy1, px, py)*diaArea2
                if(w0<-1e-9 or w1<-1e-9 or w2<-1e-9):
                    continue
                if(ortho==1):
                    zLight=w0*z0 + w1*z1 + w2*z2
                else:
                    zLight=1.0/(w0*diaZ0 + w1*diaZ1 + w2*diaZ2)
                if(zLight<depMap[j, i]):
                    depMap[j, i]=zLight
    return depMap

def renShMap(v0, v1, v2, matIds, mats, lightR, mapSize=1024):
    if(len(v0)==0):
        scMin=np.array([-1.0, -1.0, -1.0], dtype=np.float64)
        scMax=np.array([1.0, 1.0, 1.0], dtype=np.float64)
    else:
        scMin=np.minimum(np.minimum(v0.min(axis=0), v1.min(axis=0)), v2.min(axis=0))
        scMax=np.maximum(np.maximum(v0.max(axis=0), v1.max(axis=0)), v2.max(axis=0))

    cop, u, v, fwd, umin, umax, vmin, vmax, ortho=lightCam(lightR, scMin, scMax)
    depMap=rastDepthMap(v0, v1, v2, matIds, mats, cop, u, v, fwd, umin, umax, vmin, vmax, ortho, int(mapSize))

    lightCamer=np.array([
        cop[0], cop[1], cop[2],
        u[0], u[1], u[2],
        v[0], v[1], v[2],
        fwd[0], fwd[1], fwd[2],
        umin, umax, vmin, vmax, float(ortho)
    ], dtype=np.float64)

    return depMap, lightCamer

@njit(cache=True)
def shwTstMap(p, n, lightR, depMap, lightCam, bias=0.02, pcf=1):
    liType=int(lightR[Li.TYPE])
    if(liType==Li.AREA):
        return 1.0

    cop=lightCam[0:3]
    u=lightCam[3:6]
    v=lightCam[6:9]
    fwd=lightCam[9:12]
    umin=lightCam[12]
    umax=lightCam[13]
    vmin=lightCam[14]
    vmax=lightCam[15]
    ortho=int(lightCam[16])

    rel=p-cop
    xe=dot3(rel, u)
    ye=dot3(rel, v)
    ze=dot3(rel, fwd)

    if(ze<=1e-4):
        return 0.0
    if(ortho==1):
        xp=xe
        yp=ye
    else:
        xp=xe/ze
        yp=ye/ze
    s=depMap.shape[0]
    fx=((xp-umin)/(umax-umin))*s
    fy=((vmax-yp)/(vmax-vmin))*s
    cx=int(np.floor(fx))
    cy=int(np.floor(fy))

    if(cx<0 or cx>=s or cy<0 or cy>=s):
        return 1.0
    lDir, _, _=light_direction(lightR.reshape(1, -1), 0, p)
    nl=max(dot3(n, lDir), 0.0)
    effectBias=bias*max(1.0-nl, 0.15)


    kHalf=max(0, int(pcf)//2)
    litSamp=0
    totalSamp=0

    for dy in range(-kHalf, kHalf+1):
        ny=cy+dy
        if(ny<0 or ny>=s):
            continue
        for dx in range(-kHalf, kHalf+1):
            nx=cx+dx
            if(nx<0 or nx>=s):
                continue
            totalSamp=totalSamp+1
            if(ze-effectBias<=depMap[ny, nx]):
                litSamp=litSamp+1
    if(totalSamp==0):
        return 1.0
    return litSamp/totalSamp

@njit(cache=True)
def shawRay(p, n, lightR, v0, v1, v2, minNode, maxNode, left, right, start, count, trigOrder):
    liType=int(lightR[Li.TYPE])
    if(liType==Li.AREA):
        return 1.0
    origin=p + EPS_PREVIEW*n
    if(liType==Li.DIRECTIONAL):
        liDir=lightR[Li.DIRECTION:Li.DIRECTION+3]
        tmax=1e18
    else:
        lig=lightR[Li.POSITION:Li.POSITION+3]-origin
        dist=np.sqrt(dot3(lig, lig))
        if(dist<=1e-9):
            return 1.0
        liDir=lig/dist
        tmax=dist-1e-4
    if(len(minNode)==0):
        hit=brute_force_any_hit(origin, liDir, v0, v1, v2, 0.0, tmax)
        return 0.0 if hit else 1.0
    blocked=bvh_any_hit(origin, liDir, v0, v1, v2, 0.0, tmax, minNode, maxNode, left, right, start, count, trigOrder)
    
    return 0.0 if blocked else 1.0