"""Scalp growth maps, procedural cuts and a bounded strand contact solver."""

from colorsys import hsv_to_rgb
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from hair_format import load_hairstyles


STYLE_BASE={
    'microbob':'bob','asym_bob':'bob','blunt_bangs':'curtain','shag':'waves',
    'ringlets':'waves','side_sweep':'straight','low_pony':'pony','high_bun':'bun',
    'side_braid':'braid','pigtails':'pony',
}
RECIPES={'bald','crew','crop','side_part','slick','pixie','bob','lob',
         'straight','waves','curtain','pony','bun','braid',*STYLE_BASE}
BUILTIN_STYLES={style.recipe:style for style in load_hairstyles(RECIPES)}

COLOUR = (.16,.095,.067)
ACCESSORY_COLOUR = (.64,.85,.77)
SEGMENTS = 24
FIBRES = 6
DETAIL_FIBRES = 12
DETAIL_POINTS = 16
# Keep more rendered rings where a strand wraps around the scalp.
DETAIL_T = np.linspace(0.,1.,DETAIL_POINTS)**1.30
NATURAL_PALETTE = np.array((
    (.026,.019,.017), (.078,.048,.035), (.255,.144,.090), (.38,.197,.102),
    (.55,.34,.18), (.73,.56,.32), (.82,.79,.73), (.93,.92,.89),
))
DEFAULT_COLOUR = 2.


def hair_colour(tone, custom=False, saturation=.75, value=.65):
    if custom:
        return hsv_to_rgb(tone/360, saturation, value)
    return tuple(float(np.interp(tone,np.arange(len(NATURAL_PALETTE)),channel))
                 for channel in NATURAL_PALETTE.T)



def styles(sex, directory=None):
    options=load_hairstyles(RECIPES,directory) if directory else BUILTIN_STYLES.values()
    return tuple(style for style in options if sex in style.sexes)


def normalized(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-8)


def growth_map(model, sex):
    """Sample the allowed regions of the fitted skin by surface area."""
    v,f,_,joints,_=model
    _,head,crown,_=joints['spine.006']
    scale=float(crown[2]-head[2])
    centre=head+np.array((0.,.13,.42))*scale
    triangles=v[f]
    x,y,z=((triangles.mean(axis=1)-head)/scale).T
    # Raise the hairline on the forehead and temples, and lower it at
    # the nape. Restrict the sample to the head, above exposed ears.
    scalp=scalp_edge(x,y,z,sex)>0.
    beard=(z>-.36)&(z<.13)&(y<-.15)&(abs(x)<.44)
    beard &= (z<-.17)|(abs(x)>.24)|((z>-.075)&(z<.035)&(abs(x)<.18))
    cross=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    area=np.linalg.norm(cross,axis=1)
    rng=np.random.default_rng(31)
    indices=[]
    for mask,count in ((scalp,320),(beard,72 if sex=='male' else 0)):
        if count:
            eligible=np.flatnonzero(mask & (area>1e-10))
            if len(eligible):
                # Equal-area strata avoid the large holes left by independent
                # random draws on contiguous sections of the scalp.
                order=np.lexsort((x[eligible],z[eligible]//.055,y[eligible]//.055))
                eligible=eligible[order]
                area_cdf=np.cumsum(area[eligible])
                offsets=(np.arange(count)+rng.random(count))*area_cdf[-1]/count
                indices.append(eligible[np.searchsorted(area_cdf,offsets)])
            else:
                indices.append(np.empty(0,dtype=int))
        else:
            indices.append(np.empty(0,dtype=int))
    chosen=np.concatenate(indices)
    u,w=rng.random((2,len(chosen)))
    u,w=np.where(u+w>1,1-u,u),np.where(u+w>1,1-w,w)
    bary=np.column_stack((1-u-w,u,w))
    roots=np.einsum('ij,ijk->ik',bary,triangles[chosen])
    normals=normalized(cross[chosen])
    radial=roots-centre
    normals=np.where((np.sum(normals*radial,axis=1)<0)[:,None],-normals,normals)
    return GrowthMap(f[chosen],bary,roots,normals,
                     np.arange(len(chosen))>=len(indices[0]),centre,scale,head,sex,v,f)


@dataclass(frozen=True)
class GrowthMap:
    triangles: np.ndarray
    barycentric: np.ndarray
    roots: np.ndarray
    normals: np.ndarray
    facial: np.ndarray
    centre: np.ndarray
    scale: float
    head: np.ndarray
    sex: str
    vertices: np.ndarray
    faces: np.ndarray


def scalp_edge(x,y,z,sex):
    forehead=np.clip((-y-.03)/.41,0.,1.)
    line=.04+.66*forehead**1.4
    line+=.25*np.exp(-((abs(x)-.44)/.14)**2-((y-.12)/.31)**2)
    if sex=='male':
        line+=.085*forehead*np.minimum(1.,2.8*abs(x))
    return np.minimum.reduce((z-line,1.26-z,.58-np.abs(x)))


def scalp_region(vertices,head,scale,sex):
    return np.clip(.5+scalp_edge(*((vertices-head)/scale).T,sex)/.045,0.,1.)


def scalp_projection(points,growth):
    # Continuous azimuthal projection, with the crown at the centre.
    x,y,z=((points-growth.centre)/(growth.scale*np.array((.51,.67,.54)))).T
    radial=np.hypot(x,y)
    angle=np.arctan2(radial,z)
    radius=.46*angle/2.75/np.maximum(radial,1e-8)
    return np.column_stack((.5+x*radius,.5+y*radius))


@dataclass(frozen=True)
class ScalpBake:
    image: np.ndarray
    coordinates: np.ndarray

    @classmethod
    def make(cls,growth,style,guides=None,coordinates=None,value=None,colour=COLOUR):
        size=384
        if coordinates is None:
            uv=scalp_projection(growth.vertices,growth)
            mask=scalp_region(growth.vertices,growth.head,growth.scale,growth.sex)
            coordinates=np.ascontiguousarray(np.column_stack((uv,mask)),dtype='f4')
        row,col=np.mgrid[:size,:size].astype('f4')/size
        warm=.5+.22*np.sin(col*109-row*66)*np.sin(row*117+col*73)
        rng=np.random.default_rng(12)
        warm+=.08*rng.standard_normal(warm.shape,dtype='f4')
        image=np.zeros((size,size,4),dtype='u1')
        image[:,:,2]=np.round(np.clip(warm,0.,1.)*255)
        image[:,:,1]=126
        if style.recipe=='bald':
            amount=style.default if value is None else value
            follicles=gaussian_filter(rng.random((size,size),dtype='f4'),.48)
            image[:,:,0]=np.round(255*(.34+.22*follicles))
            image[:,:,3]=np.round(np.clip((follicles-.27)*amount*2.8,0.,155.))
            return cls(image,coordinates)
        if guides is None:
            return cls(image,coordinates)

        projected=scalp_projection(guides[:,:9].reshape(-1,3),growth).reshape(-1,9,2)
        delta=np.diff(projected,axis=1)
        direction=normalized(delta)
        midpoint=(projected[:,1:]+projected[:,:-1])*.5
        x,y=np.clip((midpoint*(size-1)).astype(int),0,size-1).reshape(-1,2).T
        dx,dy=direction.reshape(-1,2).T
        # A direction tensor retains the flow across guides moving in opposite
        # directions. Blurring fills holes between the sampled roots.
        tensor=np.zeros((3,size,size),dtype='f4')
        np.add.at(tensor[0],(y,x),dx*dx-dy*dy)
        np.add.at(tensor[1],(y,x),2*dx*dy)
        np.add.at(tensor[2],(y,x),1.)
        tensor=gaussian_filter(tensor,(0,8,8))
        angle=.5*np.arctan2(tensor[1],tensor[0])
        angle=np.where(tensor[2]>1e-5,angle,np.arctan2(row-.5,col-.5))
        # Integrate phase along guide-normal streamlines. This avoids seams
        # caused by directly rotating a periodic pattern at each texel.
        noise=rng.random((size,size),dtype='f4')-.5
        grain=np.zeros_like(noise)
        yy,xx=np.mgrid[:size,:size]
        for step in range(-5,6):
            xi=np.clip(np.rint(xx+step*np.cos(angle)).astype(int),0,size-1)
            yi=np.clip(np.rint(yy+step*np.sin(angle)).astype(int),0,size-1)
            grain+=noise[yi,xi]
        grain/=11.
        root_shadow=np.sqrt(tensor[2]/max(float(tensor[2].max()),1e-8))
        lightness=float(np.dot(colour,(.2126,.7152,.0722)))
        pigment=np.clip(.53+(.60+.34*lightness)*grain-(.12-.035*lightness)*root_shadow,.22,.80)
        coverage=np.full_like(col,style.scalp_density)
        if style.part_offset is not None:
            part=.5+style.part_offset*.16
            if style.property_key=='part' and value is not None:
                part+=(value-style.default)*.0013
            front=np.clip((.53-row)/.065,0.,1.)
            spread=style.part_width*.28
            gap=np.clip(1.-abs(col-part-.014*(row-.43))/spread,0.,1.)
            coverage*=1.-.83*front*gap**1.7
        image[:,:,0]=np.round(255*pigment)
        image[:,:,1]=np.round(116+38*root_shadow)
        image[:,:,3]=np.round(255*coverage)
        return cls(image,coordinates)


@dataclass(frozen=True)
class HairFinish:
    faces: np.ndarray
    uv: np.ndarray
    atlas: np.ndarray
    offsets: np.ndarray
    radii: np.ndarray
    scalp: ScalpBake

    @classmethod
    def bake(cls, groom, growth, scalp_coordinates=None, colour=COLOUR, progress=lambda *_:None):
        """Bake pigment, roughness and coverage from settled guide curves."""
        guide=groom.points
        count=len(guide)
        t=np.linspace(0.,1.,32)
        velocity=normalized(np.diff(guide,axis=1))
        curvature=np.linalg.norm(np.diff(velocity,axis=1),axis=2).mean(axis=1)
        link=np.linalg.norm(np.diff(guide,axis=1),axis=2).sum(axis=1)
        distances,_=cKDTree(groom.roots).query(groom.roots,k=4)
        crowd=np.clip(.016/np.maximum(distances[:,3],.003),0.,2.)
        rng=np.random.default_rng(719)
        phase=rng.uniform(0.,2*np.pi,(count,DETAIL_FIBRES))
        ring=np.sqrt((np.arange(DETAIL_FIBRES)+.5)/DETAIL_FIBRES)
        spread=np.where(groom.facial,.0039,.0105)
        if groom.cut in ('pony','braid','bun'):
            spread*=.78
        offsets=np.stack((np.cos(phase),np.sin(phase)),axis=-1)*ring[None,:,None]*spread[:,None,None]
        radii=np.where(groom.facial[:,None],.00023,.00038)*rng.uniform(.58,1.32,phase.shape)
        progress(72,'Generating individual fibre pigment and roughness…')
        lightness=float(np.dot(colour,(.2126,.7152,.0722)))
        variation=.13+.12*lightness
        pigment=(1.-variation+variation*rng.random(phase.shape))[:,:,None]*(.74+.26*t**.46)
        pigment*=1.-.10*np.clip(crowd[:,None,None]*(1-t),0.,1.)
        pigment+=.035*np.sin(phase[:,:,None]+t*8.+link[:,None,None]*13.)
        roughness=np.broadcast_to(.28+.055*lightness+.17*np.clip(curvature[:,None,None],0.,1.)+.10*t,pigment.shape)
        strands=count*DETAIL_FIBRES
        atlas=np.zeros((strands,len(t),4),dtype='u1')
        atlas[:strands,:,0]=np.round(np.clip(pigment.reshape(strands,-1),0.,1.)*255)
        atlas[:strands,:,1]=np.round(roughness.reshape(strands,-1)*255)
        # Start the visible fibres above the root. The scalp image fills
        # the intervening root region without a second surface at the hairline.
        fraction=np.linspace(0.,1.,len(t))
        fade=np.clip(fraction[None,:]*np.repeat(link,DETAIL_FIBRES)[:,None]/.011,0.,1.)
        atlas[:,:,3]=np.round(255*fade)
        u=(.5+DETAIL_T*(len(t)-1))/len(t)
        v=(np.arange(strands)+.5)/strands
        uv=np.stack(np.broadcast_arrays(u[None,:],v[:,None]),axis=-1)
        faces=groom.make_faces(DETAIL_FIBRES,DETAIL_POINTS)
        progress(85,'Baking scalp root coverage and pigment…')
        scalp=ScalpBake.make(growth,groom.definition,guide[~groom.facial],scalp_coordinates,groom.value,colour)
        progress(94,'Finalising strand material atlas…')
        return cls(faces,np.ascontiguousarray(np.repeat(uv.reshape(-1,2),3,axis=0),dtype='f4'),
                   atlas,offsets,radii,scalp)


class SkinContact:
    """Fit a local signed contact plane to the nearest posed skin samples."""

    def __init__(self, packed, lower, faces=None, incident=None):
        selected=np.flatnonzero(packed[:,2]>lower)
        skin=packed[selected]
        self.packed=packed
        self.faces=faces
        self.incident=incident
        self.exact_tree=None
        if faces is not None:
            self.vertex_ids=selected
            self.exact_tree=cKDTree(skin[:,:3])
        # Keep the original head samples and reduce the wider torso/arms
        # uniformly. The contact solve should fit comfortably in a frame.
        if len(skin)>24000:
            # Keep one sample per spatial cell rather than selecting
            # latitude bands, which can erase narrow shoulder surfaces.
            grid=np.floor(skin[:,:3]/.004).astype('i4')
            _,indices=np.unique(grid,axis=0,return_index=True)
            skin=skin[indices]
        self.skin=skin[:,:3]
        self.normals=skin[:,3:]
        self.tree=cKDTree(self.skin)

    def planes(self, points):
        distance,nearest=self.tree.query(points,k=4,distance_upper_bound=.105)
        valid=np.isfinite(distance)
        nearest=np.minimum(nearest,len(self.skin)-1)
        normals=self.normals[nearest]
        agreement=np.sum(normals*normals[:,:1],axis=2)>.40
        weight=np.where(valid&agreement,1/np.maximum(distance,.001)**2,0.)
        weight/=np.maximum(weight.sum(axis=1,keepdims=True),1e-8)
        normal=normalized(np.einsum('ij,ijk->ik',weight,self.normals[nearest]))
        surface=np.einsum('ij,ijk->ik',weight,self.skin[nearest])
        return normal,surface

    def correction(self, points, margin):
        normal,surface=self.planes(points)
        distance=np.einsum('ij,ij->i',points-surface,normal)
        return normal*np.maximum(margin-distance,0.)[:,None]

    def triangle_correction(self, points, margin):
        """Project strand samples against triangles of the current skin."""
        correction=np.zeros_like(points)
        if self.exact_tree is None:
            return correction
        distances,vertices=self.exact_tree.query(points,k=3)
        nearby=np.flatnonzero(distances[:,0]<.075)
        for start in range(0,len(nearby),768):
            ids=nearby[start:start+768]
            candidates=self.incident[self.vertex_ids[vertices[ids]]].reshape(len(ids),-1)
            valid=candidates>=0
            a,b,c=self.packed[self.faces[candidates],:3].transpose(2,0,1,3)
            u=b-a
            v=c-a
            source=points[ids,None]
            d=source-a
            normal=normalized(np.cross(u,v))
            signed=np.einsum('ijk,ijk->ij',d,normal)
            projected=source-signed[:,:,None]*normal
            # Plane projections outside the triangle use the closest
            # point on its boundary.
            uv=np.einsum('ijk,ijk->ij',u,v)
            uu=np.einsum('ijk,ijk->ij',u,u)
            vv=np.einsum('ijk,ijk->ij',v,v)
            du=np.einsum('ijk,ijk->ij',d,u)
            dv=np.einsum('ijk,ijk->ij',d,v)
            det=np.maximum(uu*vv-uv*uv,1e-18)
            s=(du*vv-dv*uv)/det
            t=(dv*uu-du*uv)/det
            inside=(s>=0.)&(t>=0.)&(s+t<=1.)
            dist=np.where(inside,signed**2,np.inf)
            closest=projected
            for start_point,end_point in ((a,b),(b,c),(c,a)):
                axis=end_point-start_point
                amount=np.einsum('ijk,ijk->ij',source-start_point,axis)
                amount/=np.maximum(np.einsum('ijk,ijk->ij',axis,axis),1e-12)
                edge=start_point+np.clip(amount,0.,1.)[:,:,None]*axis
                delta=source-edge
                edge_dist=np.einsum('ijk,ijk->ij',delta,delta)
                better=edge_dist<dist
                closest=np.where(better[:,:,None],edge,closest)
                dist=np.minimum(dist,edge_dist)
            winner=np.argmin(np.where(valid,dist,np.inf),axis=1)
            row=np.arange(len(ids))
            # At edges use the fitted vertex normal for a continuous
            # outward direction across adjacent triangles.
            surface=closest[row,winner]
            hit_faces=self.faces[candidates[row,winner]]
            surface_normal=normalized(self.packed[hit_faces,3:].mean(axis=1))
            face_normal=normal[row,winner]
            alignment=np.einsum('ij,ij->i',face_normal,surface_normal)
            face_normal*=np.where(alignment<0.,-1.,1.)[:,None]
            use_face=inside[row,winner]|(np.linalg.norm(surface_normal,axis=1)<.5)
            surface_normal[use_face]=face_normal[use_face]
            offset=points[ids]-surface
            signed=np.einsum('ij,ij->i',offset,surface_normal)
            hit=valid[row,winner]&(signed<margin)
            correction[ids[hit]]=surface[hit]+margin*surface_normal[hit]-points[ids[hit]]
        return correction


class Groom:
    """Style guide curves, then solve length, bend, gravity and skin contact."""

    def __init__(self, growth, style, value=None):
        self.definition=BUILTIN_STYLES.get(style) if isinstance(style,str) else style
        self.growth=growth
        self.value=(self.definition.default if value is None else value) if self.definition else 50
        self.property=self.definition.property_key if self.definition else ''
        self.adjustment=0. if not self.definition else (self.value-self.definition.default)/100
        style=style if isinstance(style,str) else style.recipe
        self.style=style
        self.cut=STYLE_BASE.get(style,style)
        face=growth.facial
        scalp=~face
        active=(np.ones(len(face),bool) if style=='raw' else
                np.zeros(len(face),bool) if style=='bald' else
                scalp|face if style in ('crop','slick') else scalp)
        self.triangles=growth.triangles[active]
        self.barycentric=growth.barycentric[active]
        self.roots=growth.roots[active]
        self.normals=growth.normals[active]
        self.facial=face[active]
        self.centre=growth.centre
        self.skin_faces=growth.faces
        self.skin_incident=None
        self.scale=growth.scale
        self.finish=None
        self.points=None
        self.previous=None
        self.last_time=None
        self.tied=self.cut in ('pony','bun','braid')
        self.rest,self.length,self.pin=self.shape()
        self.mesh_faces=self.make_faces(points=2*SEGMENTS+1 if style=='raw' else SEGMENTS+1)
        self.accessory_faces=None
        self.accessory_rest=None
        if self.tied:
            self.make_tie()

    @property
    def mesh_vertex_count(self):
        strands=(len(self.roots)*FIBRES*(SEGMENTS+1)*3 if self.finish is None
                 else len(self.finish.uv))
        return strands+(0 if self.accessory_rest is None else len(self.accessory_rest))

    def shape(self):
        root=self.roots
        normal=self.normals
        n=len(root)
        t=np.linspace(0.,1.,SEGMENTS+1)
        side=np.where(root[:,0]>0,1.,-1.)
        offset=(root-self.centre)/self.scale
        top=np.clip(offset[:,2]*1.35+.37,.10,1.)
        front=np.clip(-offset[:,1]+.17,0.,1.)
        rng=np.random.default_rng(118)
        phase=rng.uniform(0.,2*np.pi,n)
        variation=rng.uniform(.82,1.15,n)
        lengths={'raw':1.,'crew':.032,'crop':.065,'side_part':.092,
                 'slick':.121,'pixie':.088,'bob':.177,'lob':.285,
                 'straight':.600,'waves':.555,'curtain':.399,
                 'pony':.40,'bun':.20,'braid':.49,'bald':0.}
        target=np.full(n,lengths[self.cut])
        length_scale={'microbob':.64,'asym_bob':.95,'blunt_bangs':1.13,'shag':.59,
                      'ringlets':.87,'side_sweep':.90,'low_pony':.86,'high_bun':.85,
                      'side_braid':.90,'pigtails':.74}
        target*=length_scale.get(self.style,1.)
        if self.property=='length':
            target*=np.exp(self.adjustment*1.65)
        if self.property=='back':
            target*=np.exp(self.adjustment*1.65*np.clip(.55+offset[:,1],0.,1.))
        self.fringe=np.zeros(n)
        direction=normal.copy()
        axes=self.scale*np.array((.51,.67,.54))
        radial=normalized((root-self.centre)/axes)
        progress=t[None,:,None]
        pin=2
        if self.cut in ('crew','crop','side_part','slick','pixie'):
            target*=.28+.72*top
            if self.style=='side_part':
                part=np.where(root[:,0]>self.scale*(-.155+self.adjustment*.57),1.,-1.)
                direction+=np.column_stack((1.9*part,-.45*np.ones(n),.28*np.ones(n)))
            elif self.style=='slick':
                direction+=np.array((0.,2.4,.35))
            elif self.style in ('crop','pixie'):
                direction+=np.column_stack((.65*side,-1.2*front,.37*np.ones(n)))
            target*=variation
            if self.style=='crop':
                direction[:,0]+=.46*np.sin(phase)
            tangent=direction-radial*np.sum(direction*radial,axis=1,keepdims=True)
            angle=target[:,None]*t/self.scale*1.75
            swept=(radial[:,None]*np.cos(angle)[:,:,None]
                   +normalized(tangent)[:,None]*np.sin(angle)[:,:,None])
            lift=target[:,None]*(.37 if self.style=='crop' else .25)*np.sin(t*np.pi*.76)
            if self.property=='lift':
                lift*=np.exp(2.*self.adjustment)
            curve=root[:,None]+(swept-radial[:,None])*axes+normal[:,None]*lift[:,:,None]
            pin=4
        elif self.tied:
            tie=self.tie_points(side)
            thread=np.column_stack((np.sin(phase),np.cos(phase),np.sin(2*phase)))*.016
            to_tie=normalized((tie-self.centre)/axes)
            gather=np.linspace(0.,1.,10)[None,:,None]
            bridge=(1-gather)*radial[:,None]+gather*to_tie[:,None]
            side_root=np.clip(abs(offset[:,0])/.44,0.,1.)
            branch=np.column_stack((.22*side*side_root,np.zeros(n),.36*front))
            bridge+=np.sin(np.pi*gather)*branch[:,None]
            shell=(normalized(bridge)-radial[:,None])*axes
            endpoint=tie+thread*.52
            mismatch=endpoint-(root+shell[:,-1])
            curve=root[:,None]+shell+mismatch[:,None]*gather**3
            tail=np.linspace(0.,1.,SEGMENTS-8)[None,:,None][:,1:]
            tail_root=curve[:,-1:]
            if self.cut=='bun':
                angle=phase[:,None]+3.7*tail[...,0]
                coil=np.stack((.053*np.sin(angle),.045*np.ones_like(angle),
                               .047*np.cos(angle)),axis=-1)
                rest=tail_root+coil*np.sin(np.pi*tail)**.8*np.exp(1.4*self.adjustment if self.property=='bun' else 0.)
            else:
                length=(target*variation)[:,None]*tail[...,0]
                rest=tail_root+length[:,:,None]*np.array((0.,.12,-.97))
                if self.cut=='pony':
                    # The tied bundle exits along the elastic's axis.
                    # Inter-fibre bend support decays into the free tail.
                    funnel=-np.expm1(-length/.051)
                    rest[:,:,1]+=.061*funnel
                    rest[:,:,2]+=.071*funnel
                    taper=1-.89*tail**1.4
                    rest+=thread[:,None]*.88*(taper-1)
                if self.cut=='braid':
                    twist=(phase[:,None]+tail[...,0]*5.7*np.pi)
                    rest+=np.stack((np.cos(twist),np.sin(twist),np.zeros_like(twist)),axis=-1)*.012
            if self.style=='side_braid':
                rest[:,:,0]+=.085*tail[...,0]
                rest[:,:,1]-=(.09+.12*self.adjustment)*tail[...,0]**1.5
            if self.style=='pigtails':
                rest[:,:,0]+=side[:,None]*.045*tail[...,0]
            curve=np.concatenate((curve,rest),axis=1)
            pin=SEGMENTS if self.cut=='bun' else 10
        else:
            if self.cut=='curtain':
                target*=1-(.83 if self.style=='blunt_bangs' else .68)*front**2
            if self.style=='asym_bob':
                target*=1.+(.34+.55*self.adjustment)*side*front
            if self.style=='shag':
                target*=.72+.28*top+(.12+.18*self.adjustment)*np.sin(phase)
            if self.style=='side_sweep':
                target*=1.+.21*side*front
            if self.cut in ('bob','lob'):
                target*=.67+.33*top
            if self.cut in ('waves','curtain'):
                target*=variation
            # Crown sections lead into three fall zones. Nape roots keep
            # their lateral placement instead of joining a side curtain.
            rear=np.clip((offset[:,1]+.06)/.54,0.,1.)
            rear=rear**2*(3-2*rear)
            separation=np.tanh(root[:,0]/(.09*self.scale))
            sweep=(1.-rear)*np.clip((front-.24)/.46,0.,1.)
            separation+=.62*sweep*(side-separation)
            flow=np.column_stack((separation*(.68-.64*rear+.64*sweep),
                                  .27+.80*rear+.08*sweep,
                                  -.62-.57*rear+.41*sweep))
            tangent=normalized(flow-radial*np.sum(flow*radial,axis=1,keepdims=True))
            angle=(.38+.65*top+.43*sweep)*(1.-.49*rear)
            turn=angle[:,None]*(-np.expm1(-t/.19))[None,:]
            swept=(radial[:,None]*np.cos(turn)[:,:,None]
                   +tangent[:,None]*np.sin(turn)[:,:,None])
            lift=.006*(-np.expm1(-t/.16))
            curve=root[:,None]+(swept-radial[:,None])*axes+normal[:,None]*lift[None,:,None]
            drop=(.46*t+.54*t**1.45)[None,:]
            drop=drop*(1.-.51*sweep[:,None]*np.exp(-t/.25))
            if self.style!='raw':
                # Crown roots leave tangentially along the fitted head.
                # Blend in the hanging direction over the first span of hair
                # so the rest curve does not immediately cut into the scalp.
                crown=np.clip((offset[:,2]-.02)/.43,0.,1.)
                travel=target[:,None]*t
                easing=np.exp(-travel/(.52*self.scale))*(1.-t)
                drop*=1.-.93*crown[:,None]*easing
            curve[:,:,2]-=target[:,None]*drop
            curve[:,:,1]+=(.014+.034*rear[:,None])*t[None,:]
            if self.cut in ('waves','curtain'):
                turns,amp=(15,.023) if self.style=='ringlets' else (5,.025)
                if self.property=='coil':
                    turns*=np.exp(1.25*self.adjustment)
                    amp*=np.exp(-.7*self.adjustment)
                if self.property=='wave':
                    amp*=np.exp(1.6*self.adjustment)
                wave=amp*np.sin(t[None,:]*turns*np.pi+phase[:,None])*np.sin(t*np.pi*.85)
                curve[:,:,0]+=wave
                curve[:,:,1]+=.50*wave
            if self.cut=='bob':
                curve[:,:,0]-=(.019+(.034*(.54+self.adjustment) if self.property=='turn' else 0.))*side[:,None]*t**3
            if self.style=='side_sweep':
                curve[:,:,0]+=(.105+.15*self.adjustment)*front[:,None]*t[None,:]**1.4
            if self.style=='raw':
                # Resample by arc length so the uncut guide segments sum
                # to exactly one metre before the first constraint step.
                direction=np.diff(curve,axis=1)
                curve[:,1:]=root[:,None]+np.cumsum(normalized(direction)/SEGMENTS,axis=1)
        if self.style in ('blunt_bangs','curtain','side_sweep','pixie','crop'):
            # Grow a dedicated panel from the frontal hairline, in front
            # of the fitted forehead. Shortening side guides cannot create
            # a fringe because their normal routing sends them backwards.
            face_width=np.abs(root[:,0])/self.scale
            front_root=np.clip((front-.41)/.22,0.,1.)
            self.fringe=front_root*np.clip((.54-face_width)/.105,0.,1.)*(~self.facial)
            frontal=self.fringe>.32
            if frontal.any():
                centre=self.growth.head
                style=self.style
                drop={'blunt_bangs':.44,'curtain':.63,'side_sweep':.40,'pixie':.29,'crop':.24}[style]
                bend={'blunt_bangs':.04,'curtain':.31,'side_sweep':.40,'pixie':.23,'crop':.12}[style]
                local_side=side[frontal] if style in ('blunt_bangs','curtain') else 1.
                end=root[frontal].copy()
                end[:,0]+=self.scale*bend*local_side
                end[:,0]=np.clip(end[:,0],-.56*self.scale,.56*self.scale)
                length=np.clip(drop+.51*self.adjustment,.07,.90)
                end[:,2]=np.minimum(end[:,2]-.02*self.scale,centre[2]+self.scale*(.88-length))
                amount=t[None,:,None]
                start=root[frontal,None]
                fringe=start+(end[:,None]-start)*amount
                # Fit the forelock to this forehead's sagittal contour
                # instead of extrapolating forward from each root.
                skin=self.growth.vertices
                head=self.growth.head
                face=skin[(skin[:,1]<head[1]-.10*self.scale)
                          & (skin[:,2]>head[2]+.26*self.scale)
                          & (abs(skin[:,0])<.62*self.scale)]
                if len(face)>=8:
                    projected=fringe.reshape(-1,3)
                    tree=cKDTree(face[:,(0,2)])
                    distance,nearest=tree.query(projected[:,(0,2)],k=8)
                    weight=1./np.maximum(distance,.008*self.scale)**2
                    reference=np.sum(face[nearest,1]*weight,axis=1)/weight.sum(axis=1)
                    clearance=self.scale*(.027+.015*np.sin(np.pi*t))
                    target=reference.reshape(fringe.shape[:2])-clearance
                    mix=np.clip(t*7.,0.,1.)
                    fringe[:,:,1]+=(target-fringe[:,:,1])*mix
                curve[frontal]=fringe
        if self.facial.any() and self.style!='raw':
            facial_length=.013 if self.style=='slick' else .0045
            fall=normalized(.45*normal[self.facial]+np.array((0.,0.,-1.)))
            curve[self.facial]=root[self.facial,None]+fall[:,None]*progress*facial_length
        segment=np.linalg.norm(np.diff(curve,axis=1),axis=2)
        if self.style=='raw':
            segment.fill(1/SEGMENTS)
        return curve,segment,pin

    def tie_points(self, side):
        lateral=(.46*side if self.style=='pigtails' else
                 np.full(len(side),.38 if self.style=='side_braid' else .40 if self.style=='low_pony' else 0.))
        high={'low_pony':-.09,'high_bun':.65,'pigtails':.35}.get(
            self.style,.56 if self.cut=='pony' else -.14)
        if self.property=='tie':
            high+=self.adjustment*.81
        return self.centre+np.column_stack((lateral,np.full(len(side),.70),
                                          np.full(len(side),high)))*self.scale

    def make_tie(self):
        # A translucent sizing proxy for the elastic at the gathering point.
        groups=(self.rest[self.roots[:,0]<0,9],self.rest[self.roots[:,0]>=0,9]) if self.style=='pigtails' else (self.rest[:,9],)
        angle=np.arange(20)*2*np.pi/20
        axis=normalized(np.array((0.,.78,.63)) if self.cut=='pony' else np.array((0.,1.,0.)))
        across=np.cross((1.,0.,0.),axis)
        radial=np.cos(angle)[:,None]*np.array((1.,0.,0.))+np.sin(angle)[:,None]*across
        vertices=[]
        faces=[]
        for group in groups:
            if not len(group):
                continue
            ring=group.mean(axis=0)+radial*.020
            shell=np.stack([ring+.002*(c*radial+s*axis)
                            for c,s in ((1,0),(0,1),(-1,0),(0,-1))],axis=1)
            ids=np.arange(80).reshape(20,4)+80*len(vertices)
            a,b,c,d=ids,np.roll(ids,-1,axis=1),np.roll(np.roll(ids,-1,axis=1),-1,axis=0),np.roll(ids,-1,axis=0)
            vertices.append(shell.reshape(-1,3))
            faces.append(np.concatenate((np.stack((a,b,c),axis=-1),
                                         np.stack((a,c,d),axis=-1))).reshape(-1,3))
        self.accessory_rest=np.concatenate(vertices)
        self.accessory_faces=np.concatenate(faces)

    def make_faces(self,fibres=FIBRES,points=SEGMENTS+1):
        v=np.arange(len(self.roots)*fibres*points*3,dtype='i4')
        rows=v.reshape(-1,points,3)
        a=rows[:,:-1]
        b=np.roll(a,-1,axis=2)
        c=np.roll(rows[:,1:],-1,axis=2)
        d=rows[:,1:]
        return np.concatenate((np.stack((a,b,c),axis=-1),np.stack((a,c,d),axis=-1))).reshape(-1,3)

    def contact_topology(self):
        if self.skin_incident is None:
            faces=self.skin_faces
            count=int(faces.max())+1
            flat=faces.ravel()
            order=np.argsort(flat,kind='stable')
            frequency=np.bincount(flat,minlength=count)
            start=np.r_[0,np.cumsum(frequency[:-1])]
            offset=np.arange(len(flat))-np.repeat(start,frequency)
            table=np.full((count,int(frequency.max())),-1,dtype='i4')
            table[flat[order],offset]=order//3
            self.skin_incident=table
        return self.skin_incident

    def frame(self, packed):
        rows=packed[self.triangles,:3]
        roots=np.einsum('ij,ijk->ik',self.barycentric,rows)
        reference=self.roots-self.roots.mean(axis=0)
        posed=roots-roots.mean(axis=0)
        u,_,vh=np.linalg.svd(reference.T@posed)
        if np.linalg.det(u@vh)<0.:
            u[:,-1]*=-1
        rotation=u@vh
        goal=(self.rest-self.roots[:,None])@rotation+roots[:,None]
        return roots,rotation,goal

    def settle(self, packed, now=None):
        if not len(self.roots):
            return []
        roots,rotation,goal=self.frame(packed)
        points=self.points
        if points is None or now is None or self.last_time is None:
            points=goal.copy()
            previous=points.copy()
            count=25 if self.tied else 18
            dt=1/90
        else:
            previous=self.previous
            count=3 if self.tied else 2
            dt=np.clip((now-self.last_time)/count,.003,.018)
        lower=min(points[:,:,2].min(),goal[:,:,2].min())-.05
        contact=SkinContact(packed,lower,self.skin_faces,self.contact_topology())
        mobility=np.ones(SEGMENTS+1)
        mobility[:self.pin]=0.
        style_hold=.055 if self.style=='raw' else .28
        if self.cut in ('pony','braid'):
            t=np.linspace(0.,1.,SEGMENTS+1)
            style_hold=.012+.15*(1-t)**4
            if self.cut=='pony':
                arc=np.r_[0.,np.cumsum(self.length.mean(axis=0))]
                exit_distance=np.maximum(arc-arc[self.pin-1],0.)
                style_hold+=.54*np.exp(-exit_distance/.058)
            style_hold=style_hold[None,:,None]
        for _ in range(count):
            velocity=(points-previous)*(.94 if self.tied else .87)
            previous=points.copy()
            points+=velocity
            points[:,:,2]-=9.80665*dt**2*mobility
            hold=style_hold
            if self.fringe.any():
                hold=.28+.39*self.fringe[:,None,None]
            points+=hold*(goal-points)*mobility[None,:,None]
            for iteration in range(3):
                points[:,:self.pin]=goal[:,:self.pin]
                for parity in (0,1):
                    start=slice(parity,-1,2)
                    end=slice(parity+1,None,2)
                    edge=points[:,end]-points[:,start]
                    distance=np.linalg.norm(edge,axis=-1)
                    a,b=mobility[start],mobility[end]
                    step=edge*((distance-self.length[:,parity::2])
                               /np.maximum(distance*(a+b),1e-8))[:,:,None]
                    points[:,start]+=step*a[None,:,None]
                    points[:,end]-=step*b[None,:,None]
                if iteration==2:
                    free=points[:,1:]
                    flat=free.reshape(-1,3)
                    free+=contact.correction(flat,.0017).reshape(free.shape)
                    if self.style!='raw':
                        # Test link interiors as well as nodes. Curved
                        # shoulders can pass between consecutive samples.
                        for t in (.33,.67):
                            interior=(1.-t)*points[:,:-1]+t*points[:,1:]
                            correction=contact.correction(interior.reshape(-1,3),.0025).reshape(interior.shape)
                            points[:,1:]+=correction*mobility[None,1:,None]
                            points[:,:-1]+=correction*mobility[None,:-1,None]
                        free+=contact.correction(flat,.0025).reshape(free.shape)
            points[:,0]=roots
        if self.style=='raw':
            self.enforce_uncut_length(points,contact,rotation)
        else:
            free=points[:,1:]
            exact=contact.triangle_correction(free.reshape(-1,3),.0026).reshape(free.shape)
            free+=exact
            previous[:,1:]+=exact
        self.points=points
        self.previous=previous
        self.last_time=now
        self.contact=contact
        return roots,rotation

    def advance(self, packed, now=None):
        if not len(self.roots):
            return []
        roots,rotation=self.settle(packed,now)
        layers=[(self.mesh(packed),COLOUR,1.)]
        if self.accessory_rest is not None:
            tie=(self.accessory_rest-self.roots.mean(axis=0))@rotation+roots.mean(axis=0)
            layers.append(((tie.astype('f4'),self.accessory_faces),ACCESSORY_COLOUR,.32))
        return layers

    def quick_preview(self,packed,contact):
        if self.style=='bald':
            mask=scalp_region(self.growth.vertices,self.growth.head,self.scale,self.growth.sex)
            faces=self.skin_faces[(mask[self.skin_faces]>.65).all(axis=1)]
            if not self.value or not len(faces):
                return None
            vertices,index=np.unique(faces,return_inverse=True)
            surface=packed[vertices]
            return (surface[:,:3]+surface[:,3:]*.0018).astype('f4'),index.reshape(-1,3)
        _,_,goal=self.frame(packed)
        # A guide tube every few roots is sufficient to show the changing
        # silhouette. Keep all frontal guides to show short fringe cuts.
        chosen=np.flatnonzero((np.arange(len(goal))%6==0)|(self.fringe>.5))
        points=goal[chosen,::2].copy()
        t=np.linspace(0.,1.,points.shape[1])
        points[:,:,2]-=.012*t[None,:]**2
        free=points[:,1:]
        for _ in range(2):
            free+=contact.correction(free.reshape(-1,3),.0024).reshape(free.shape)
        tangent=normalized(np.gradient(points,axis=1))
        axis=np.eye(3)[np.argmin(np.abs(tangent[:,0]),axis=1)]
        width=normalized(np.cross(tangent,axis[:,None]))
        depth=np.cross(tangent,width)
        angle=np.arange(3)*2*np.pi/3
        rings=width[:,:,None]*np.cos(angle)[None,None,:,None]+depth[:,:,None]*np.sin(angle)[None,None,:,None]
        radius=.0035*(1.-.76*t)
        vertices=(points[:,:,None]+rings*radius[None,:,None,None]).reshape(-1,3)
        rings=np.arange(len(vertices),dtype='i4').reshape(len(chosen),len(t),3)
        a=rings[:,:-1]
        b=np.roll(a,-1,axis=2)
        d=rings[:,1:]
        c=np.roll(d,-1,axis=2)
        faces=np.concatenate((np.stack((a,b,c),-1),np.stack((a,c,d),-1))).reshape(-1,3)
        return vertices.astype('f4'),faces

    def enforce_uncut_length(self, points, contact, rotation):
        # Reconstruct each inextensible link on its radius sphere. At
        # contact, keep the direction on the allowed side of the local
        # skin plane while retaining the pre-projection tangential motion.
        free=points[:,1:]
        normal,surface=contact.planes(free.reshape(-1,3))
        normal=normal.reshape(free.shape)
        surface=surface.reshape(free.shape)
        targets=free.copy()
        for index in range(SEGMENTS):
            root=points[:,index]
            obstacle=normal[:,index]
            direction=normalized(targets[:,index]-root)
            if index==0:
                # A growing fibre must leave its actual follicle outward
                # before gravity pulls the free length down.
                outward=self.normals@rotation
                dot=np.sum(direction*outward,axis=1,keepdims=True)
                direction=normalized(direction+outward*np.maximum(.38-dot,0.))
            length=self.length[:,index,None]
            target_dot=np.sum(direction*obstacle,axis=1,keepdims=True)
            clearance=np.sum((root-surface[:,index])*obstacle,axis=1,keepdims=True)
            required=np.clip((.0017-clearance)/length,-1.,1.)
            tangent=normalized(direction-target_dot*obstacle)
            guarded=tangent*np.sqrt(1-required**2)+obstacle*required
            hit=(target_dot<required)&(np.linalg.norm(obstacle,axis=1,keepdims=True)>.5)
            points[:,index+1]=root+length*np.where(hit,guarded,direction)

    def mesh(self, packed):
        points=self.points
        finish=self.finish
        if finish is not None:
            sample=DETAIL_T*SEGMENTS
            lo=np.minimum(sample.astype(int),SEGMENTS-1)
            alpha=(sample-lo)[None,:,None]
            points=points[:,lo]*(1-alpha)+points[:,lo+1]*alpha
        if self.style=='raw':
            # Resolve rendered fibres at half-link intervals, retaining
            # the original one-metre inextensible guide constraints.
            expanded=np.empty((len(points),2*SEGMENTS+1,3),dtype=points.dtype)
            expanded[:,::2]=points
            expanded[:,1::2]=(points[:,:-1]+points[:,1:])*.5
            points=expanded
        tangent=normalized(np.gradient(points,axis=1))
        axis=np.eye(3)[np.argmin(np.abs(tangent[:,0]),axis=1)]
        width=normalized(np.cross(tangent,axis[:,None]))
        depth=np.cross(tangent,width)
        if finish is not None:
            t=DETAIL_T
            x,y=finish.offsets.transpose(2,0,1)
            lateral=x[:,:,None,None]*width[:,None]+y[:,:,None,None]*depth[:,None]
            spread=(.15+.85*np.sin(np.pi*.88*t)**.65)[None,None,:,None]
            bundle=points[:,None]+lateral*spread
            # Rendered followers spread beyond their solved guides.
            # Project their centres too, excluding anchored root rings.
            free=bundle[:,:,1:]
            free+=self.contact.correction(free.reshape(-1,3),.0015).reshape(free.shape)
            flat=free.reshape(-1,3)
            correction=self.contact.triangle_correction(flat,.0018)
            # A large correction at a tight fold can move a fibre
            # against a second face. Check those fibres again.
            moved=np.linalg.norm(correction,axis=1)>.002
            correction[moved]+=self.contact.triangle_correction(flat[moved]+correction[moved],.0018)
            free+=correction.reshape(free.shape)
            # Hair can chord across a convex temple even when both rings are
            # clear. Share each head-contact correction across the two rings
            # so their link follows the scalp. The anchored base stays fixed.
            centres=(bundle[:,:,1:-1]+bundle[:,:,2:])*.5
            head_floor=points[~self.facial,0,2].mean()-.55*self.scale
            near_scalp=(centres[:,:,:,2]>head_floor)&~self.facial[:,None,None]
            offset=self.contact.triangle_correction(centres[near_scalp],.0022)
            correction=np.zeros_like(centres)
            correction[near_scalp]=offset
            impulse=np.zeros_like(bundle)
            impulse[:,:,1:-1]+=correction
            impulse[:,:,2:]+=correction
            count=np.zeros(bundle.shape[:3],dtype='f4')
            contact=np.any(correction!=0.,axis=-1)
            count[:,:,1:-1]+=contact
            count[:,:,2:]+=contact
            bundle+=impulse/np.maximum(count,1.)[:,:,:,None]
            # Blend follower roots to the scalp plane. Pose animation
            # re-evaluates the same offsets in the current strand frame.
            angle=np.arange(3)*2*np.pi/3
            circle=np.cos(angle)[None,None,:,None]*width[:,:,None]+np.sin(angle)[None,None,:,None]*depth[:,:,None]
            cross=circle[:,None]*finish.radii[:,:,None,None,None]*(1-.80*t)[None,None,:,None,None]
            strand_vertices=(bundle[:,:,:,None]+cross).reshape(-1,3)
            return strand_vertices.astype('f4'),finish.faces
        angles=np.arange(FIBRES)*2*np.pi/FIBRES
        spread=np.where(self.facial,.0018,.0090)
        offsets=np.cos(angles)[None,:,None,None]*width[:,None]+np.sin(angles)[None,:,None,None]*depth[:,None]
        t=np.linspace(0.,1.,points.shape[1])
        bundle=points[:,None]+offsets*spread[:,None,None,None]*(np.sin(t*np.pi*.85)**.48)[None,None,:,None]
        if self.style=='raw':
            # Non-root fibres are independently constrained against the
            # scalp; guide clearance alone is insufficient for a bundle.
            free=bundle[:,:,1:]
            free+=self.contact.correction(free.reshape(-1,3),.0035).reshape(free.shape)
            floor=self.growth.head[2]-.45*self.scale
            for _ in range(2):
                chosen=free[...,2]>floor
                free[chosen]+=self.contact.triangle_correction(free[chosen],.0035)
                midpoints=(bundle[:,:,1:-1]+bundle[:,:,2:])*.5
                selected=midpoints[...,2]>floor
                correction=np.zeros_like(midpoints)
                correction[selected]=self.contact.triangle_correction(midpoints[selected],.0035)
                bundle[:,:,1:-1]+=correction*.5
                bundle[:,:,2:]+=correction*.5
        circle=np.arange(3)*2*np.pi/3
        radius=np.where(self.facial,.00065,.00155)
        cross=np.cos(circle)[None,None,:,None]*width[:,:,None]+np.sin(circle)[None,None,:,None]*depth[:,:,None]
        cross*=radius[:,None,None,None]*(1-.73*t)[None,:,None,None]
        strand_vertices=bundle[:,:,:,None]+cross[:,None]
        if self.style=='raw':
            # The radius of the rendered strand is part of the contact
            # envelope. Apply the strongest contact impulse to its whole
            # ring, preserving the cross-section and the rooted base.
            rings=strand_vertices[:,:,1:]
            for _ in range(6):
                near=rings.mean(axis=3)[...,2]>floor
                samples=rings[near]
                correction=self.contact.triangle_correction(samples.reshape(-1,3),.001).reshape(samples.shape)
                strongest=np.linalg.norm(correction,axis=-1).argmax(axis=-1)
                rings[near]+=correction[np.arange(len(samples)),strongest,None,:]
        return strand_vertices.reshape(-1,3).astype('f4'),self.mesh_faces


def draw_style_icon(widget,context,style,adjusting=False):
    context.translate(widget.get_allocated_width()/2-31,0)
    context.set_source_rgb(.56,.68,.78)
    context.set_line_width(1.4)
    context.move_to(19,28)
    context.curve_to(16,10,43,9,43,28)
    context.curve_to(44,40,35,47,31,47)
    context.curve_to(26,46,18,39,19,28)
    context.stroke()
    context.set_source_rgb(.95,.77,.59)
    context.set_line_width(2.7)
    paths=style.adjust_icon if adjusting else style.icon
    for x,y,*controls in paths:
        context.move_to(x,y)
        context.curve_to(*controls)
    context.stroke()
    return False
