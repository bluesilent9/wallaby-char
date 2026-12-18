"""Join an extracted middle surface to the original terminal anatomy."""

import numpy as np


def clip_surface(points, faces, axis, plane, keep_high):
    """Clip triangles at a plane and return oriented boundary loops."""
    plane += 1e-7
    side = points[:,axis] > plane
    if not keep_high:
        side = ~side
    counts = side[faces].sum(axis=1)
    kept = faces[counts==3].tolist()
    intersections = {}
    boundary = {}
    additions = []

    def cut(i,j):
        key = tuple(sorted((i,j)))
        if key not in intersections:
            weight = (plane-points[i,axis])/(points[j,axis]-points[i,axis])
            intersections[key] = len(points)+len(additions)
            additions.append(points[i]+weight*(points[j]-points[i]))
        return intersections[key]

    for triangle in faces[(counts>0)&(counts<3)]:
        polygon = []
        for i,j in zip(triangle,np.roll(triangle,-1)):
            if side[i]:
                polygon.append(i)
            if side[i]!=side[j]:
                polygon.append(cut(i,j))
        for i in range(1,len(polygon)-1):
            kept.append([polygon[0],polygon[i],polygon[i+1]])
        for i,j in zip(polygon,np.roll(polygon,-1)):
            if min(i,j)>=len(points):
                boundary[i] = j

    loops = []
    while boundary:
        start=next(iter(boundary))
        loop=[start]
        successor=boundary.pop(start)
        while successor!=start:
            loop.append(successor)
            successor=boundary.pop(successor)
        loops.append(np.array(loop))
    if additions:
        points=np.vstack((points,additions))
    faces=np.array(kept,dtype='i4')
    used=np.unique(faces)
    indices=np.full(len(points),-1,dtype='i4')
    indices[used]=np.arange(len(used))
    return points[used],indices[faces],[indices[loop] for loop in loops]


def bridge(points, first, second):
    # The loops have opposite boundary orientation. Bring both traversals
    # into the same order, then interleave by normalized arc length.
    second = second[::-1]
    delta = points[first,None]-points[second]
    i,j = np.unravel_index(np.argmin(np.einsum('...i,...i->...',delta,delta)),delta.shape[:2])
    first = np.roll(first,-i)
    second = np.roll(second,-j)
    spans=[]
    for loop in (first,second):
        distance=np.cumsum(np.linalg.norm(points[loop]-points[np.roll(loop,-1)],axis=1))
        spans.append(distance/distance[-1])
    i=j=0
    triangles=[]
    while i<len(first) or j<len(second):
        a,b=first[i%len(first)],second[j%len(second)]
        if j==len(second) or (i<len(first) and spans[0][i]<=spans[1][j]):
            i+=1
            triangles.append((first[i%len(first)],a,b))
        else:
            j+=1
            triangles.append((a,b,second[j%len(second)]))
    return triangles


def preserve_anatomical_detail(points,faces,source,source_faces,stature):
    """Keep supplied high-detail surfaces outside the simulated torso."""
    for axis,position,keep_high in ((0,.346*stature,False),(0,-.346*stature,True),
                                    (2,.095*stature,True),(2,.853*stature,False)):
        # Stop each surface short of the other. Overlapping rims make
        # the bridge double back and hide triangles in the viewport.
        inset = .004 if keep_high else -.004
        body_clip=clip_surface(points,faces,axis,position+inset,keep_high)
        end_clip=clip_surface(source,source_faces,axis,position-inset,not keep_high)
        bulk,body_faces,body_loops=body_clip
        ends,end_faces,end_loops=end_clip
        if len(body_loops)!=len(end_loops):
            raise ValueError('The fitted limb cross-section could not be joined.')
        offset=len(bulk)
        joined=np.vstack((bulk,ends))
        end_loops=[loop+offset for loop in end_loops]
        links=[]
        for loop in body_loops:
            centre=joined[loop].mean(axis=0)
            best=min(range(len(end_loops)),key=lambda i:np.linalg.norm(joined[end_loops[i]].mean(axis=0)-centre))
            links.extend(bridge(joined,loop,end_loops.pop(best)))
        points,faces=joined,np.vstack((body_faces,end_faces+offset,links))
    return points,faces.astype('i4')
