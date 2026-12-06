import math
import numpy as np

from numba import njit

from . import camera as Cam
from . import materials as Mat
from . import lights as Li
from . import shading as Sh
from .glass import clipNearTrig, edgeFun, eye2screen, renderTransp, world2eye
from .culling import backfaceCull, viewVolumeCull
from .shadows import projectedShadow, renShMap, shawRay, shwTstMap
from .vecmath import dot3


@njit(cache=True)
def reasteriseOpaque(v0, v1, v2, n0, n1, n2, matIds, mats, camera, width, height):
    zbuf=np.full((height, width), np.inf, dtype=np.float64)
    triBuf=np.full((height, width), -1, dtype=np.int64)
    posBuf=np.zeros((height, width, 3), dtype=np.float64)
    nBuf=np.zeros((height, width, 3), dtype=np.float64)
    cop=camera[Cam.COP:Cam.COP+3]
    u=camera[Cam.U:Cam.U+3]
    v=camera[Cam.V:Cam.V+3]
    fwd=camera[Cam.FWD:Cam.FWD+3]
    d=camera[Cam.D]
    umin=camera[Cam.UMIN]
    umax=camera[Cam.UMAX]
    vmin=camera[Cam.VMIN]
    vmax=camera[Cam.VMAX]
    near=camera[Cam.NEAR]
    e0=np.empty(3, dtype=np.float64)
    e1=np.empty(3, dtype=np.float64)
    e2=np.empty(3, dtype=np.float64)
    
    for i in range(v0.shape[0]):
        if(mats[matIds[i], Mat.ALPHA]<1.0):
            continue

        e0[0], e0[1], e0[2]=world2eye(v0[i], cop, u, v, fwd)
        e1[0], e1[1], e1[2]=world2eye(v1[i], cop, u, v, fwd)
        e2[0], e2[1], e2[2]=world2eye(v2[i], cop, u, v, fwd)
        if(e0[2]<near and e1[2]<near and e2[2]<near):
            continue

        out, pOut, nOut=clipNearTrig(e0, e1, e2, n0[i], n1[i], n2[i], near)
        if(out<3):
            continue
        for j in range(1, out-1):
            c0=pOut[0]
            c1=pOut[j]
            c2=pOut[j+1]
            cn0=nOut[0]
            cn1=nOut[j]
            cn2=nOut[j+1]
            sx0, sy0, iz0=eye2screen(c0[0], c0[1], c0[2], d, umin, umax, vmin, vmax, width, height)
            sx1, sy1, iz1=eye2screen(c1[0], c1[1], c1[2], d, umin, umax, vmin, vmax, width, height)
            sx2, sy2, iz2=eye2screen(c2[0], c2[1], c2[2], d, umin, umax, vmin, vmax, width, height)

            area2=edgeFun(sx0, sy0, sx1, sy1, sx2, sy2)
            if(abs(area2)<1e-12):
                continue
            diaArea2=1.0/area2
            xmin = max(0, int(np.floor(min(sx0, min(sx1, sx2)))))
            xmax = min(width-1, int(np.ceil(max(sx0, max(sx1, sx2)))))
            ymin = max(0, int(np.floor(min(sy0, min(sy1, sy2)))))
            ymax = min(height-1, int(np.ceil(max(sy0, max(sy1, sy2)))))
            
            pw0=(cop + (c0[0]*u) + (c0[1]*v) + (c0[2]*fwd))*iz0
            pw1=(cop + (c1[0]*u) + (c1[1]*v) + (c1[2]*fwd))*iz1
            pw2=(cop + (c2[0]*u) + (c2[1]*v) + (c2[2]*fwd))*iz2
            nw0=cn0*iz0
            nw1=cn1*iz1
            nw2=cn2*iz2
            for k in range(ymin, ymax+1):
                py=k+0.5
                for w in range(xmin, xmax+1):
                    px=w+0.5
                    w0=edgeFun(sx1, sy1, sx2, sy2, px, py)*diaArea2
                    w1=edgeFun(sx2, sy2, sx0, sy0, px, py)*diaArea2
                    w2=edgeFun(sx0, sy0, sx1, sy1, px, py)*diaArea2
                    if(w0<-1e-9 or w1<-1e-9 or w2<-1e-9):
                        continue

                    iz=(w0*iz0)+(w1*iz1)+(w2*iz2)
                    if(iz<=0.0):
                        continue
                    ze=1.0/iz
                    if(ze<zbuf[k, w]):
                        zbuf[k, w]=ze
                        triBuf[k, w]=i
                        posBuf[k, w]=((w0*pw0) + (w1*pw1) + (w2*pw2))*ze
                        nInterp=((w0*nw0) + (w1*nw1) + (w2*nw2))*ze
                        nLen=np.sqrt(dot3(nInterp, nInterp))
                        if(nLen>1e-12):
                            nBuf[k, w]=nInterp/nLen
                        else:
                            nBuf[k, w]=n0[i]
    return zbuf, triBuf, posBuf, nBuf

@njit(cache=True)
def shadeOpaqueBuffer(img, zbuf, triBuf, posBuf, normBuf, matIds, mats, lights, Ia, camera, shawMod, v0, v1, v2, nodeMin, nodeMax, left, right, start, count, trigOrder, depMaps, liCams, bias, pcf):
    height, width=zbuf.shape
    cop=camera[Cam.COP:Cam.COP+3]
    numLights=lights.shape[0]
    vis=np.ones(numLights, dtype=np.float64)
    for i in range(height):
        for j in range(width):
            t=triBuf[i, j]
            if(t<0):
                continue
            p=posBuf[i, j]
            n=normBuf[i, j]
            eyes=cop-p
            eLen=np.sqrt(dot3(eyes, eyes))
            ee=eyes/eLen if eLen>1e-12 else -camera[Cam.FWD:Cam.FWD+3]
            n=Sh.face_forward(n, ee)

            for k in range(numLights):
                liType=int(lights[k, Li.TYPE])
                if(liType==Li.AREA or shawMod==0):
                    vis[k]=1.0
                elif(shawMod==1):
                    vis[k]=shawRay(p, n, lights[k], v0, v1, v2, nodeMin, nodeMax, left, right, start, count, trigOrder)
                elif(shawMod==2):
                    if(liType==Li.SPOT or liType==Li.DIRECTIONAL or liType==Li.POINT):
                        vis[k]=shwTstMap(p, n, lights[k], depMaps[k], liCams[k], bias, pcf)
                    else:
                        vis[k]=shawRay(p, n, lights[k], v0, v1, v2, nodeMin, nodeMax, left, right, start, count, trigOrder)
                else:
                    vis[k]=1.0
            img[i, j]=Sh.shade_hit(p, n, ee, mats, matIds[t], lights, vis, Ia, True, True, True)

    return img

@njit(cache=True)
def rastProjShaw(img, zbuf, sv0, sv1, sv2, camera, shadowColor, depthEps=2e-3):
    height, width=zbuf.shape
    cop=camera[Cam.COP:Cam.COP+3]
    u=camera[Cam.U:Cam.U+3]
    v=camera[Cam.V:Cam.V+3]
    fwd=camera[Cam.FWD:Cam.FWD+3]
    d=camera[Cam.D]
    umin=camera[Cam.UMIN]
    umax=camera[Cam.UMAX]
    vmin=camera[Cam.VMIN]
    vmax=camera[Cam.VMAX]
    near=camera[Cam.NEAR]
    e0=np.empty(3, dtype=np.float64)
    e1=np.empty(3, dtype=np.float64)
    e2=np.empty(3, dtype=np.float64)
    nZero=np.zeros(3, dtype=np.float64)
    for i in range(sv0.shape[0]):
        e0[0], e0[1], e0[2]=world2eye(sv0[i], cop, u, v, fwd)
        e1[0], e1[1], e1[2]=world2eye(sv1[i], cop, u, v, fwd)
        e2[0], e2[1], e2[2]=world2eye(sv2[i], cop, u, v, fwd)
        if(e0[2]<near and e1[2]<near and e2[2]<near):
            continue
        out, pOut, _=clipNearTrig(e0, e1, e2, nZero, nZero, nZero, near)
        for j in range(1, out-1):
            c0=pOut[0]
            c1=pOut[j]
            c2=pOut[j+1]
            sx0, sy0, iz0=eye2screen(c0[0], c0[1], c0[2], d, umin, umax, vmin, vmax, width, height)
            sx1, sy1, iz1=eye2screen(c1[0], c1[1], c1[2], d, umin, umax, vmin, vmax, width, height)
            sx2, sy2, iz2=eye2screen(c2[0], c2[1], c2[2], d, umin, umax, vmin, vmax, width, height)
            area=edgeFun(sx0, sy0, sx1, sy1, sx2, sy2)
            if(abs(area)<1e-12):
                continue
            diaArea=1.0/area
            xmin=max(0, int(np.floor(min(sx0, min(sx1, sx2)))))
            xmax=min(width-1, int(np.ceil(max(sx0, max(sx1, sx2)))))
            ymin=max(0, int(np.floor(min(sy0, min(sy1, sy2)))))
            ymax=min(height-1, int(np.ceil(max(sy0, max(sy1, sy2)))))
            for k in range(ymin, ymax+1):
                py=k+0.5
                for w in range(xmin, xmax+1):
                    px=w+0.5
                    w0=edgeFun(sx1, sy1, sx2, sy2, px, py)*diaArea
                    w1=edgeFun(sx2, sy2, sx0, sy0, px, py)*diaArea
                    w2=edgeFun(sx0, sy0, sx1, sy1, px, py)*diaArea
                    if w0 < -1e-9 or w1 < -1e-9 or w2 < -1e-9:
                        continue
                    iz=w0*iz0+w1*iz1+w2*iz2
                    if iz <= 0.0:
                        continue
                    ze=1.0/iz
                    if ze <= zbuf[k, w]+depthEps:
                        img[k, w]=shadowColor
    return img

def findFloorPl(v0, v1, v2):
    if len(v0)==0:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64), 0.0
    allY=np.concatenate([v0[:, 1], v1[:, 1], v2[:, 1]])
    minY=float(np.min(allY))
    return np.array([0.0, 1.0, 0.0], dtype=np.float64), -minY

def rasterise(v0, v1, v2, n0, n1, n2, matIds, mats, lights, camera, width, height, background, Ia, bvh=None, shadows="map", map_size=1024, bias=0.02, pcf=1, transparency="bsp", cull=True, seed=0):
    totalTris=len(v0)
    culledFrustum=0
    culledBackface=0
    rv0=v0
    rv1=v1
    rv2=v2
    rn0=n0
    rn1=n1
    rn2=n2
    rmatIds=matIds
    if(cull and totalTris>0):
        keepVol, culledFrustum=viewVolumeCull(rv0, rv1, rv2, camera, bvh=bvh)
        rv0, rv1, rv2=rv0[keepVol], rv1[keepVol], rv2[keepVol]
        rn0, rn1, rn2=rn0[keepVol], rn1[keepVol], rn2[keepVol]
        rmatIds=rmatIds[keepVol]
        keepBf, culledBackface=backfaceCull(rv0, rv1, rv2, rmatIds, mats, camera)
        rv0, rv1, rv2=rv0[keepBf], rv1[keepBf], rv2[keepBf]
        rn0, rn1, rn2=rn0[keepBf], rn1[keepBf], rn2[keepBf]
        rmatIds=rmatIds[keepBf]
    img=np.broadcast_to(np.asarray(background, dtype=np.float64), (height, width, 3)).copy()
    if len(rv0)==0:
        return img, {"total_tris": totalTris, "culled_frustum": culledFrustum, "culled_backface": culledBackface}
    if bvh is not None:
        nodeMin, nodeMax, left, right, start, count, trigOrder=bvh
    else:
        nodeMin=np.zeros((0, 3), dtype=np.float64)
        nodeMax=np.zeros((0, 3), dtype=np.float64)
        left=np.zeros(0, dtype=np.int64)
        right=np.zeros(0, dtype=np.int64)
        start=np.zeros(0, dtype=np.int64)
        count=np.zeros(0, dtype=np.int64)
        trigOrder=np.zeros(0, dtype=np.int64)
    numLights=lights.shape[0]
    depMaps=np.zeros((max(numLights, 1), map_size, map_size), dtype=np.float64)
    liCams=np.zeros((max(numLights, 1), 17), dtype=np.float64)
    shawMod={"none": 0, "rays": 1, "map": 2, "planar": 3}.get(shadows, 2)
    if(shawMod==2):
        for k in range(numLights):
            liType=int(lights[k, Li.TYPE])
            if(liType in (Li.SPOT, Li.DIRECTIONAL, Li.POINT)):
                dm, lc=renShMap(v0, v1, v2, matIds, mats, lights[k], mapSize=map_size)
                depMaps[k]=dm
                liCams[k]=lc
    zbuf, triBuf, posBuf, normBuf=reasteriseOpaque(rv0, rv1, rv2, rn0, rn1, rn2, rmatIds, mats, camera, width, height)
    opMask=mats[matIds, Mat.ALPHA]>=1.0
    opInd=np.nonzero(opMask)[0]
    opMap=np.full(len(v0), -1, dtype=np.int64)
    opMap[opInd]=np.arange(len(opInd), dtype=np.int64)
    opTrigOrder=opMap[trigOrder[opMap[trigOrder]>=0]] if len(trigOrder)>0 else trigOrder
    opV0=np.ascontiguousarray(v0[opInd])
    opV1=np.ascontiguousarray(v1[opInd])
    opV2=np.ascontiguousarray(v2[opInd])
    img=shadeOpaqueBuffer(
        img, zbuf, triBuf, posBuf, normBuf, rmatIds, mats, lights, Ia, camera,
        shawMod, opV0, opV1, opV2, nodeMin, nodeMax, left, right, start, count, opTrigOrder,
        depMaps, liCams, float(bias), int(pcf)
    )
    if shawMod==3 and len(opV0)>0:
        planeN, planeD=findFloorPl(opV0, opV1, opV2)
        shadowColor=np.asarray(Ia, dtype=np.float64)*0.25
        for k in range(numLights):
            if int(lights[k, Li.TYPE])!=Li.AREA:
                sv0, sv1, sv2, _=projectedShadow(opV0, opV1, opV2, lights[k], planeN, planeD)
                if len(sv0)>0:
                    img=rastProjShaw(img, zbuf, sv0, sv1, sv2, camera, shadowColor)
    img=renderTransp(img, zbuf, rv0, rv1, rv2, rn0, rn1, rn2, rmatIds, mats, lights, Ia, camera, method=transparency, seed=seed)
    stats={"total_tris":totalTris, "culled_frustum":culledFrustum, "culled_backface":culledBackface}
    return img, stats
