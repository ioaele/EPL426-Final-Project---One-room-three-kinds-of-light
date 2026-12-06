import numpy as np
from numba import njit

from . import camera as Cam
from . import materials as Mat
from . import shading as Sh
from .vecmath import dot3

BAYER_4X4=(np.array(
        [[0, 8, 2, 10],
         [12, 4, 14, 6],
         [3, 11, 1, 9],
         [15, 7, 13, 5],], dtype=np.float64,)+0.5) / 16.0



@njit(cache=True)
def world2eye(point, cop, u, v, fwd):
    rel=point-cop
    xe=dot3(rel, u)
    ye=dot3(rel, v)
    ze=dot3(rel, fwd)
    return xe, ye, ze

@njit(cache=True)
def eye2screen(xe, ye, ze, d, umin, umax, vmin, vmax, width, height):
    #Lecture 10 sl.13
    diaZ=1.0/ze
    xp=d*xe*diaZ
    yp=d*ye*diaZ
    #umin,umax,vmin,vmax =float left,right,bottom,top
    sx=((xp-umin)/(umax-umin))*width
    sy=((vmax-yp)/(vmax-vmin))*height
    return sx, sy, diaZ

@njit(cache=True)
def edgeFun(ax, ay, bx, by, px, py):
    return ((px-ax)*(by-ay))-((py-ay)*(bx-ax))

@njit(cache=True)
def clipNearTrig(p0, p1, p2, n0, n1, n2, near):
    pIn=np.empty((3,3), dtype=np.float64)
    nIn=np.empty((3,3), dtype=np.float64)
    pIn[0]=p0
    pIn[1]=p1
    pIn[2]=p2
    nIn[0]=n0
    nIn[1]=n1
    nIn[2]=n2
    pOut=np.empty((4,3), dtype=np.float64)
    nOut=np.empty((4,3), dtype=np.float64)
    out=0
    for i in range(3):
        j=(i+1)%3
        pa=pIn[i]
        pb=pIn[j]
        na=nIn[i]
        nb=nIn[j]
        za=pa[2]
        zb=pb[2]
        aIn= za>=near
        bIn= zb>=near
        
        if aIn and bIn:
            pOut[out]=pb
            nOut[out]=nb
            out=out+1
        elif aIn and not bIn:
            t=(near-za)/(zb-za)
            pOut[out]=pa + t*(pb-pa)
            nOut[out]=na + t*(nb-na)
            out=out+1
        elif bIn and not aIn:
            t=(near-za)/(zb-za)
            pOut[out]=pa + t*(pb-pa)
            nOut[out]=na + t*(nb-na)
            out=out+1
            
            pOut[out]=pb
            nOut[out]=nb
            out=out+1
    return out, pOut, nOut

def buildBsp(tris):
    if not tris:
        return None
    pivot=tris[0]
    p0, p1, p2, n0, n1, n2, mid=pivot
    fn=np.cross(p1-p0, p2-p0)
    norm=np.linalg.norm(fn)
    if(norm<1e-12):
        return {"coplanar": [pivot], "front": buildBsp(tris[1:]), "back": None}
    fn=fn/norm
    d=-np.dot(fn, p0)
    coplanar=[pivot]
    frontList=[]
    backList=[]
    eps=1e-6
    for tri in tris[1:]:
        q0, q1, q2, qn0, qn1, qn2, qmid=tri
        pts=[q0, q1, q2]
        nrms=[qn0, qn1, qn2]
        dists=[float(np.dot(fn, q)+d) for q in pts]
        if all(abs(x) <= eps for x in dists):
            coplanar.append(tri)
        elif all(x >= -eps for x in dists):
            frontList.append(tri)
        elif all(x <= eps for x in dists):
            backList.append(tri)
        else:
            fPts, fNrms=[], []
            bPts, bNrms=[], []
            for idx in range(3):
                nxt=(idx+1) % 3
                a=pts[idx]
                b=pts[nxt]
                na=nrms[idx]
                nb=nrms[nxt]
                da=dists[idx]
                db=dists[nxt]
                if(da>= -eps):
                    fPts.append(a)
                    fNrms.append(na)
                if(da<=eps):
                    bPts.append(a)
                    bNrms.append(na)
                if (da>eps and db<-eps) or (da<-eps and db>eps):
                    t=da/(da-db)
                    ip=a+t*(b-a)
                    inrm=na+t*(nb-na)
                    nl=np.linalg.norm(inrm)
                    if(nl>1e-12):
                        inrm=inrm/nl
                    fPts.append(ip)
                    fNrms.append(inrm)
                    bPts.append(ip)
                    bNrms.append(inrm)
            for k in range(1, len(fPts)-1):
                frontList.append((fPts[0], fPts[k], fPts[k+1], fNrms[0], fNrms[k], fNrms[k+1], qmid))
            for k in range(1, len(bPts)-1):
                backList.append((bPts[0], bPts[k], bPts[k+1], bNrms[0], bNrms[k], bNrms[k+1], qmid))
    return {"plane": (fn, d), "coplanar": coplanar, "front": buildBsp(frontList), "back": buildBsp(backList),}

def travBspBa2Fr(node, cop, outList):
    if node is None:
        return
    if "plane" not in node:
        outList.extend(node["coplanar"])
        travBspBa2Fr(node["front"], cop, outList)
        return
    fn, d=node["plane"]
    side=float(np.dot(fn, cop)+d)
    if(side>=0.0):
        travBspBa2Fr(node["back"], cop, outList)
        outList.extend(node["coplanar"])
        travBspBa2Fr(node["front"], cop, outList)
    else:
        travBspBa2Fr(node["front"], cop, outList)
        outList.extend(node["coplanar"])
        travBspBa2Fr(node["back"], cop, outList)

@njit(cache=True)
def rasteriseTransparentOrdered(img, zbuf, v0, v1, v2, n0, n1, n2, matIds, mats, lights, Ia, camera, modeCode, bayerMat, seed):
    height, width=zbuf.shape
    cop=camera[Cam.COP:Cam.COP+3]
    u=camera[Cam.U:Cam.U+3]
    v=camera[Cam.V:Cam.V+3]
    fwd=camera[Cam.FWD:Cam.FWD+3]
    d=camera[Cam.D]
    umin, umax, vmin, vmax=camera[Cam.UMIN], camera[Cam.UMAX], camera[Cam.VMIN], camera[Cam.VMAX]
    near=camera[Cam.NEAR]
    vis=np.ones(lights.shape[0], dtype=np.float64)
    e0=np.empty(3, dtype=np.float64)
    e1=np.empty(3, dtype=np.float64)
    e2=np.empty(3, dtype=np.float64)
    for i in range(v0.shape[0]):
        alpha=mats[matIds[i], Mat.ALPHA]
        if(alpha>=1.0):
            continue
        e0[0], e0[1], e0[2]=world2eye(v0[i], cop, u, v, fwd)
        e1[0], e1[1], e1[2]=world2eye(v1[i], cop, u, v, fwd)
        e2[0], e2[1], e2[2]=world2eye(v2[i], cop, u, v, fwd)
        if(e0[2]<near and e1[2]<near and e2[2]<near):
            continue
        out, pOut, nClip=clipNearTrig(e0, e1, e2, n0[i], n1[i], n2[i], near)
        for j in range(1, out-1):
            c0, c1, c2=pOut[0], pOut[j], pOut[j+1]
            cn0, cn1, cn2=nClip[0], nClip[j], nClip[j+1]
            sx0, sy0, iz0=eye2screen(c0[0], c0[1], c0[2], d, umin, umax, vmin, vmax, width, height)
            sx1, sy1, iz1=eye2screen(c1[0], c1[1], c1[2], d, umin, umax, vmin, vmax, width, height)
            sx2, sy2, iz2=eye2screen(c2[0], c2[1], c2[2], d, umin, umax, vmin, vmax, width, height)
            area=edgeFun(sx0, sy0, sx1, sy1, sx2, sy2)
            if abs(area) < 1e-12:
                continue
            diaArea=1.0/area
            xmin=max(0, int(np.floor(min(sx0, min(sx1, sx2)))))
            xmax=min(width-1, int(np.ceil(max(sx0, max(sx1, sx2)))))
            ymin=max(0, int(np.floor(min(sy0, min(sy1, sy2)))))
            ymax=min(height-1, int(np.ceil(max(sy0, max(sy1, sy2)))))
            pw0=(cop+c0[0]*u+c0[1]*v+c0[2]*fwd)*iz0
            pw1=(cop+c1[0]*u+c1[1]*v+c1[2]*fwd)*iz1
            pw2=(cop+c2[0]*u+c2[1]*v+c2[2]*fwd)*iz2
            nw0=cn0*iz0
            nw1=cn1*iz1
            nw2=cn2*iz2
            for k in range(ymin, ymax+1):
                py=k+0.5
                if modeCode==2:
                    np.random.seed(seed+k*1009+i*37)
                for w in range(xmin, xmax+1):
                    px=w+0.5
                    w0=edgeFun(sx1, sy1, sx2, sy2, px, py)*diaArea
                    w1=edgeFun(sx2, sy2, sx0, sy0, px, py)*diaArea
                    w2=edgeFun(sx0, sy0, sx1, sy1, px, py)*diaArea
                    if(w0<-1e-9 or w1<-1e-9 or w2<-1e-9):
                        continue
                    iz=w0*iz0+w1*iz1+w2*iz2
                    if(iz<=0.0):
                        continue
                    ze=1.0/iz
                    if(ze>=zbuf[k, w]):
                        continue
                    if(modeCode==1):
                        thresh=bayerMat[k & 3, w & 3]
                        if alpha <= thresh:
                            continue
                    elif(modeCode==2):
                        if(alpha<=np.random.random()):
                            continue
                    p=(w0*pw0+w1*pw1+w2*pw2)*ze
                    nInterp=(w0*nw0+w1*nw1+w2*nw2)*ze
                    nLen=np.sqrt(dot3(nInterp, nInterp))
                    n=nInterp/nLen if nLen > 1e-12 else n0[i]
                    eyes=cop-p
                    eLen=np.sqrt(dot3(eyes, eyes))
                    ee=eyes/eLen if eLen > 1e-12 else -fwd
                    n=Sh.face_forward(n, ee)
                    cs=Sh.shade_hit(p, n, ee, mats, matIds[i], lights, vis, Ia, True, False, False)
                    if(modeCode==0):
                        img[k, w]=alpha*cs+(1.0-alpha)*img[k, w]
                    else:
                        zbuf[k, w]=ze
                        img[k, w]=cs
    return img

@njit(cache=True)
def collectAbufferFragms(zbuf, v0, v1, v2, n0, n1, n2, matIds, mats, lights, Ia, camera, maxFrags=32):
    height, width=zbuf.shape
    fragDepth=np.full((height, width, maxFrags), np.inf, dtype=np.float64)
    fragColor=np.zeros((height, width, maxFrags, 3), dtype=np.float64)
    fragAlpha=np.zeros((height, width, maxFrags), dtype=np.float64)
    fragCount=np.zeros((height, width), dtype=np.int32)
    cop=camera[Cam.COP:Cam.COP+3]
    u=camera[Cam.U:Cam.U+3]
    v=camera[Cam.V:Cam.V+3]
    fwd=camera[Cam.FWD:Cam.FWD+3]
    d=camera[Cam.D]
    umin, umax, vmin, vmax=camera[Cam.UMIN], camera[Cam.UMAX], camera[Cam.VMIN], camera[Cam.VMAX]
    near=camera[Cam.NEAR]
    vis=np.ones(lights.shape[0], dtype=np.float64)
    e0=np.empty(3, dtype=np.float64)
    e1=np.empty(3, dtype=np.float64)
    e2=np.empty(3, dtype=np.float64)
    for t in range(v0.shape[0]):
        alpha=mats[matIds[t], Mat.ALPHA]
        if(alpha>=1.0):
            continue
        e0[0], e0[1], e0[2]=world2eye(v0[t], cop, u, v, fwd)
        e1[0], e1[1], e1[2]=world2eye(v1[t], cop, u, v, fwd)
        e2[0], e2[1], e2[2]=world2eye(v2[t], cop, u, v, fwd)
        if e0[2] < near and e1[2] < near and e2[2] < near:
            continue
        out, pOut, nClip=clipNearTrig(e0, e1, e2, n0[t], n1[t], n2[t], near)
        for k in range(1, out-1):
            c0, c1, c2=pOut[0], pOut[k], pOut[k+1]
            cn0, cn1, cn2=nClip[0], nClip[k], nClip[k+1]
            sx0, sy0, iz0=eye2screen(c0[0], c0[1], c0[2], d, umin, umax, vmin, vmax, width, height)
            sx1, sy1, iz1=eye2screen(c1[0], c1[1], c1[2], d, umin, umax, vmin, vmax, width, height)
            sx2, sy2, iz2=eye2screen(c2[0], c2[1], c2[2], d, umin, umax, vmin, vmax, width, height)
            area=edgeFun(sx0, sy0, sx1, sy1, sx2, sy2)
            if abs(area) < 1e-12:
                continue
            diaArea=1.0/area
            xmin=max(0, int(np.floor(min(sx0, min(sx1, sx2)))))
            xmax=min(width-1, int(np.ceil(max(sx0, max(sx1, sx2)))))
            ymin=max(0, int(np.floor(min(sy0, min(sy1, sy2)))))
            ymax=min(height-1, int(np.ceil(max(sy0, max(sy1, sy2)))))
            pw0=(cop+c0[0]*u+c0[1]*v+c0[2]*fwd)*iz0
            pw1=(cop+c1[0]*u+c1[1]*v+c1[2]*fwd)*iz1
            pw2=(cop+c2[0]*u+c2[1]*v+c2[2]*fwd)*iz2
            nw0=cn0*iz0
            nw1=cn1*iz1
            nw2=cn2*iz2
            for i in range(ymin, ymax+1):
                py=i+0.5
                for j in range(xmin, xmax+1):
                    px=j+0.5
                    w0=edgeFun(sx1, sy1, sx2, sy2, px, py)*diaArea
                    w1=edgeFun(sx2, sy2, sx0, sy0, px, py)*diaArea
                    w2=edgeFun(sx0, sy0, sx1, sy1, px, py)*diaArea
                    if w0 < -1e-9 or w1 < -1e-9 or w2 < -1e-9:
                        continue
                    iz=w0*iz0+w1*iz1+w2*iz2
                    if iz <= 0.0:
                        continue
                    ze=1.0/iz
                    if ze >= zbuf[i, j]:
                        continue
                    idx=fragCount[i, j]
                    if idx >= maxFrags:
                        continue
                    p=(w0*pw0+w1*pw1+w2*pw2)*ze
                    nInterp=(w0*nw0+w1*nw1+w2*nw2)*ze
                    nLen=np.sqrt(dot3(nInterp, nInterp))
                    n=nInterp/nLen if nLen > 1e-12 else n0[t]
                    eyes=cop-p
                    eLen=np.sqrt(dot3(eyes, eyes))
                    ee=eyes/eLen if eLen > 1e-12 else -fwd
                    n=Sh.face_forward(n, ee)
                    cs=Sh.shade_hit(p, n, ee, mats, matIds[t], lights, vis, Ia, True, False, False)
                    fragDepth[i, j, idx]=ze
                    fragColor[i, j, idx]=cs
                    fragAlpha[i, j, idx]=alpha
                    fragCount[i, j]=idx+1
    return fragDepth, fragColor, fragAlpha, fragCount

@njit(cache=True)
def resolveAbuffer(img, fragDepth, fragColor, fragAlpha, fragCount):
    height, width=fragCount.shape
    for i in range(height):
        for j in range(width):
            out=fragCount[i, j]
            if out==0:
                continue
            for a in range(1, out):
                kd=fragDepth[i, j, a]
                kc0, kc1, kc2=fragColor[i, j, a, 0], fragColor[i, j, a, 1], fragColor[i, j, a, 2]
                ka=fragAlpha[i, j, a]
                b=a-1
                while(b>=0 and fragDepth[i, j, b]<kd):
                    fragDepth[i, j, b+1]=fragDepth[i, j, b]
                    fragColor[i, j, b+1, 0]=fragColor[i, j, b, 0]
                    fragColor[i, j, b+1, 1]=fragColor[i, j, b, 1]
                    fragColor[i, j, b+1, 2]=fragColor[i, j, b, 2]
                    fragAlpha[i, j, b+1]=fragAlpha[i, j, b]
                    b=b-1
                fragDepth[i, j, b+1]=kd
                fragColor[i, j, b+1, 0]=kc0
                fragColor[i, j, b+1, 1]=kc1
                fragColor[i, j, b+1, 2]=kc2
                fragAlpha[i, j, b+1]=ka
            for k in range(out):
                al=fragAlpha[i, j, k]
                img[i, j]=al*fragColor[i, j, k]+(1.0-al)*img[i, j]
    return img

def renderTransp(img, zbuf, v0, v1, v2, n0, n1, n2, matIds, mats, lights, Ia, camera, method="bsp", seed=0):
    if len(v0)==0:
        return img
    transMask=mats[matIds, Mat.ALPHA]<1.0
    if not np.any(transMask):
        return img
    v0tr=np.ascontiguousarray(v0[transMask])
    v1tr=np.ascontiguousarray(v1[transMask])
    v2tr=np.ascontiguousarray(v2[transMask])
    n0tr=np.ascontiguousarray(n0[transMask])
    n1tr=np.ascontiguousarray(n1[transMask])
    n2tr=np.ascontiguousarray(n2[transMask])
    trMatIds=np.ascontiguousarray(matIds[transMask])
    if(method=="abuffer"):
        fDepth, fColor, fAlpha, fCount=collectAbufferFragms(zbuf, v0tr, v1tr, v2tr, n0tr, n1tr, n2tr, trMatIds, mats, lights, Ia, camera)
        return resolveAbuffer(img, fDepth, fColor, fAlpha, fCount)
    if(method=="sorted"):
        cop=camera[Cam.COP:Cam.COP+3]
        fwd=camera[Cam.FWD:Cam.FWD+3]
        centers=(v0tr+v1tr+v2tr)/3.0
        depths=(centers-cop) @ fwd
        order=np.argsort(-depths)
        return rasteriseTransparentOrdered(img, zbuf, v0tr[order], v1tr[order], v2tr[order], n0tr[order], n1tr[order], n2tr[order], trMatIds[order], mats, lights, Ia, camera, 0, BAYER_4X4, int(seed))
    if(method=="bsp"):
        tris=[(v0tr[j], v1tr[j], v2tr[j], n0tr[j], n1tr[j], n2tr[j], int(trMatIds[j]))for j in range(len(v0tr))]
        tree=buildBsp(tris)
        ordered=[]
        travBspBa2Fr(tree, camera[Cam.COP:Cam.COP+3], ordered)
        if not ordered:
            return img
        bv0=np.array([x[0] for x in ordered], dtype=np.float64)
        bv1=np.array([x[1] for x in ordered], dtype=np.float64)
        bv2=np.array([x[2] for x in ordered], dtype=np.float64)
        bn0=np.array([x[3] for x in ordered], dtype=np.float64)
        bn1=np.array([x[4] for x in ordered], dtype=np.float64)
        bn2=np.array([x[5] for x in ordered], dtype=np.float64)
        bmat=np.array([x[6] for x in ordered], dtype=np.int64)
        return rasteriseTransparentOrdered(img, zbuf, bv0, bv1, bv2, bn0, bn1, bn2, bmat, mats, lights, Ia, camera, 0, BAYER_4X4, int(seed))
    if(method=="screen-door"):
        return rasteriseTransparentOrdered(img, zbuf, v0tr, v1tr, v2tr, n0tr, n1tr, n2tr, trMatIds, mats, lights, Ia, camera, 1, BAYER_4X4, int(seed))
    if(method=="stochastic"):
        return rasteriseTransparentOrdered(img, zbuf, v0tr, v1tr, v2tr, n0tr, n1tr, n2tr, trMatIds, mats, lights, Ia, camera, 2, BAYER_4X4, int(seed))
    raise ValueError(f"Unknown transparency method: {method!r}")
