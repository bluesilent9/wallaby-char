"""Metric configuration and bounded, reduced-order anatomy generation."""
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import numpy as np
from distribution import (BONE_DEFAULT, BONE_HEIGHT, FAT_DEFAULT, MUSCLE_DEFAULT, SHARES,
                          bone_group, regional_budgets, regions)

ASSETS = Path(__file__).resolve().parent / 'assets'
PROFILES = ('Round', 'Teardrop', 'Bell', 'Conical', 'Relaxed', 'Ski slope')
LIMITS = {'height': (130, 215), 'bmi': (14, 50), 'cup': (0, 25),
          'fullness': (50, 180), 'skin_stretch': (50, 180),
          'muscle': (55, 180), 'glutes': (55, 180)}
PALETTE = ((.76,.73,.59), (.69,.24,.24), (.88,.65,.32), (.54,.62,.70))

@dataclass(frozen=True)
class Config:
    sex: str = 'female'
    height: int = 162
    bmi: int = 25
    cup: int = 2
    fullness: int = 100
    skin_stretch: int = 100
    profile: int = 0
    muscle: int = 100
    glutes: int = 100
    fat_distribution: tuple = FAT_DEFAULT
    muscle_distribution: tuple = MUSCLE_DEFAULT
    bone_distribution: tuple = BONE_DEFAULT

def glute_mass(c):
    """Nominal bilateral gluteal muscle mass in the body budget."""
    return (.92 if c.sex == 'female' else 1.16)*(c.height/170)**2.35*c.muscle/100

def masses(c):
    h = c.height / 100
    total = c.bmi * h*h
    # Body proportions predict a nominal underbust span. This is a fit
    # estimate. The extrapolation beyond ordinary fitted sizes is synthetic.
    underbust = h*.445 + (c.bmi-22)*.007 + (c.muscle-100)*.00055
    volume_l = cup_volume(c,underbust) if c.sex == 'female' else 0.
    bone = (5.5 if c.sex == 'female' else 7.5)*(h/1.70)**2.55
    muscle = (20.0 if c.sex == 'female' else 27.0)*(h/1.70)**2.35*c.muscle/100
    muscle += glute_mass(c) * (c.glutes/100 - 1)
    other = (21.0 if c.sex == 'female' else 23.0)*(h/1.70)**2.6
    breast = 1.90*volume_l
    return total, bone, muscle, other, breast, total-bone-muscle-other-breast, volume_l, underbust

def cup_volume(c, underbust):
    # Approximate Australian fit-study volumes near a 75 cm underbust.
    # The single-letter slider simplifies DD and adjacent grading systems.
    # M and Z are continuous design extrapolations beyond this calibration.
    stages=(0,1,2,3,4,5,6,7,8,12,25)
    litres=(.16,.24,.32,.43,.59,.80,1.03,1.20,1.40,2.12,4.35)
    return float(np.interp(c.cup,stages,litres))*(underbust/.746)**2

def feasible(c):
    total, _, _, _, _, fat, volume, underbust = masses(c)
    if not .075 * total <= fat <= .57 * total:
        return False
    if c.sex == 'male':
        return True
    stature = c.height / 163
    frame_width = underbust / (.746 * stature)
    # Greater subcutaneous allowance gives the envelope more room, but
    # the independently calculated tissue budget still has to pass.
    extra_envelope = .44 * max(0, c.bmi - 25)
    limit = (2.40 + extra_envelope) * stature**3.35 * frame_width**1.15
    limit *= 1 - .19*max(c.fullness/100-1, 0) + .16*(c.skin_stretch/100-1)
    return volume <= limit


def smooth(lo, hi, value):
    t = np.clip((value-lo)/(hi-lo),0,1)
    return t*t*(3-2*t)

def frame(c, landmarks):
    """Fit rigid bone endpoints to sex-specific anatomical landmarks."""
    h = c.height / 100
    joints = {}
    def add(name, parent, head, tail, radius):
        group=bone_group(name)
        size=c.bone_distribution[group]/BONE_DEFAULT[group]
        joints[name]=(parent,landmarks['joint_'+head],landmarks['joint_'+tail],radius*h*np.sqrt(size))
    trunk=(
        ('spine',None,'spine_head','spine_tail',.027),
        ('spine.001','spine','spine_tail','spine.001_tail',.025),
        ('spine.002','spine.001','spine.001_tail','spine.002_tail',.026),
        ('spine.003','spine.002','spine.002_tail','spine.003_tail',.028),
        ('spine.004','spine.003','spine.004_head','spine.004_tail',.014),
        ('spine.005','spine.004','spine.004_tail','spine.005_tail',.015),
        ('spine.006','spine.005','spine.005_tail','spine.006_tail',.041),
    )
    for bone in trunk:
        add(*bone)
    for side in ('.L','.R'):
        limb=(
            ('pelvis','spine','pelvis{0}_head','pelvis{0}_tail',.031),
            ('thigh','pelvis{0}','thigh{0}_head','thigh{0}_tail',.030),
            ('shin','thigh{0}','thigh{0}_tail','shin{0}_tail',.022),
            ('foot','shin{0}','shin{0}_tail','foot{0}_tail',.013),
            ('toe','foot{0}','foot{0}_tail','toe{0}_tail',.009),
            ('shoulder','spine.003','shoulder{0}_head','shoulder{0}_tail',.014),
            ('upper_arm','shoulder{0}','upper_arm{0}_head','upper_arm{0}_tail',.015),
            ('forearm','upper_arm{0}','upper_arm{0}_tail','forearm{0}_tail',.012),
            ('hand','forearm{0}','forearm{0}_tail','f_middle.01{0}_head',.010),
        )
        for name,parent,head,tail,radius in limb:
            add(name+side,parent.format(side),head.format(side),tail.format(side),radius)
        for digit in ('thumb','f_index','f_middle','f_ring','f_pinky'):
            for segment in range(1,4):
                name=f'{digit}.{segment:02d}{side}'
                parent=f'{digit}.{segment-1:02d}{side}' if segment>1 else 'hand'+side
                head=parent+'_tail' if segment>1 else name+'_head'
                add(name,parent,head,name+'_tail',.0023)
    return joints

def skinning(joints,weight_names,original,vertices):
    weights=np.zeros((len(vertices),len(joints)),dtype='f4')
    lookup={name:i for i,name in enumerate(joints)}
    for i,name in enumerate(weight_names):
        if name in lookup:
            target=name
        elif name.startswith(('palm.','thumb.','f_')):
            target='hand'+name[-2:]
        elif name.startswith('breast.'):
            target='spine.003'
        elif name.startswith('heel.'):
            target='foot'+name[-2:]
        else:
            target='spine.006'
        weights[:,lookup[target]] += original[:,i]
    sums=weights.sum(1)
    missing=sums<1e-6
    if missing.any():
        points=np.stack([(a+b)/2 for _,a,b,_ in joints.values()])
        nearest=np.argmin(np.linalg.norm(vertices[missing,None]-points,axis=2),axis=1)
        weights[missing,nearest]=1.
    return weights/weights.sum(1,keepdims=True)

def capsule(a,b,width):
    direction = b-a
    length = np.linalg.norm(direction)
    axis = direction/max(length,1e-9)
    u = np.cross(axis,(0,1,0))
    if np.linalg.norm(u) < .1:
        u = np.cross(axis,(1,0,0))
    u /= np.linalg.norm(u)
    w = np.cross(axis,u)
    phi = np.linspace(0,2*np.pi,20,endpoint=False)
    radial = np.cos(phi)[:,None]*u+np.sin(phi)[:,None]*w
    # Rounded articular ends and a narrower shaft.
    positions = (0., .04, .11, .29, .52, .72, .88, .96, 1.)
    radii = (.003,.67,1.,.80,.70,.76,.99,.66,.003)
    v = np.concatenate([a + p*direction + width*r*radial for p,r in zip(positions,radii)])
    base = np.arange(20)
    following = (base+1)%20
    f = np.concatenate([np.stack((base+i*20, following+i*20, base+(i+1)*20),1)
                        for i in range(8)]+
                       [np.stack((following+i*20,following+(i+1)*20,base+(i+1)*20),1)
                        for i in range(8)])
    return v,f

def combine(parts):
    vertices=[]; faces=[]; offset=0
    for v,f in parts:
        vertices.append(v)
        faces.append(f+offset)
        offset += len(v)
    return np.concatenate(vertices),np.concatenate(faces)

def skin_coordinates(c, original, baseline, stature):
    v=original.astype(float).copy()
    proportion=(v[:,2]-baseline)/stature
    h=c.height/100
    delta=h-(1.62 if c.sex=='female' else 1.77)
    # Shoes, cranial length, torso and legs have separate stature responses.
    shift=delta/h*np.interp(proportion,(0,.05,.31,.53,.80,.90,1),
                            (0,-.046,-.13,-.065,.035,.043,0))
    v[:,2]=h*(proportion+shift)
    width_scale=(h/stature)**.69
    v[:,:2]*=width_scale
    if c.bone_distribution!=BONE_DEFAULT:
        rest=np.r_[0.,np.cumsum(BONE_HEIGHT)/SHARES]
        fitted=np.r_[0.,np.cumsum(c.bone_distribution[:len(BONE_HEIGHT)])/SHARES]
        v[:,2]=h*np.interp(v[:,2]/h,rest,fitted)
        # The transverse chain starts at the chest and carries each joint
        # into the next segment. Use the same map on landmarks and skin.
        bounds=arm_chain(c.sex)*width_scale
        width=np.diff(bounds)*np.r_[1.,np.asarray(c.bone_distribution[6:])/100.]
        reach=np.abs(v[:,0])
        arm=smooth(.47,.57,proportion)
        shift=np.interp(reach,bounds,np.r_[0.,np.cumsum(width)-bounds[1:]])
        v[:,0]+=np.sign(v[:,0])*shift*arm

    return v

class Thorax:
    """Parametric ribs and anterior support wall for the fitted stature."""

    def __init__(self,c):
        self.config=c
        self.height=c.height/100
        self.female=c.sex=='female'
        self.width=.097 if self.female else .105
        self.depth=.077 if self.female else .083
        self.drop=.022 if self.female else .017
        self.spacing=.013 if self.female else .012

    def anterior_offset(self,x):
        width=self.height*self.width
        section=np.clip(x/width,-1.25,1.25)
        # Smooth support envelope over sternum, costal cartilage and
        # lateral ribs. No periodic rib ridges in the collision wall.
        offset=self.height*self.depth*(.52*section**2+.20*section**4)
        slope=self.depth/self.width*(1.04*section+.80*section**3)
        return offset,np.where(abs(section)<1.25,slope,0.)

    def cartilage_anchor(self,index,spine_y):
        h=self.height
        z=h*(.812-index*self.spacing-2*self.drop+max(index-5,0)*.007)
        y=spine_y-h*self.depth*(1.65+.12*index/6)
        return y,z

    def sternum(self,spine_y):
        h=self.height
        top_y,top_z=self.cartilage_anchor(0,spine_y)
        bottom_y,bottom_z=self.cartilage_anchor(6,spine_y)
        z=np.array([top_z+.010*h,top_z+.006*h,top_z,top_z-.015*h,
                    bottom_z+.010*h,bottom_z,bottom_z-.010*h])
        y=np.interp(z,[bottom_z,top_z],[bottom_y,top_y])
        half_width=h*np.array([.006,.013,.014,.010,.008,.008,.003])
        half_depth=h*np.array([.002,.004,.004,.003,.003,.0025,.0015])
        angle=np.arange(12)*(2*np.pi/12)
        rows=np.stack((half_width[:,None]*np.cos(angle),
                       y[:,None]+half_depth[:,None]*np.sin(angle),
                       np.broadcast_to(z[:,None],(len(z),len(angle)))),axis=-1)
        start=np.arange((len(z)-1)*len(angle))
        adjacent=(start//len(angle))*len(angle)+(start+1)%len(angle)
        faces=np.vstack((np.column_stack((start,adjacent,start+len(angle))),
                         np.column_stack((adjacent,adjacent+len(angle),start+len(angle)))))
        ring=np.arange(1,len(angle)-1)
        cap=np.column_stack((np.zeros(len(ring),dtype=int),ring,ring+1))
        faces=np.vstack((faces[:,::-1],cap,cap[:,::-1]+(len(z)-1)*len(angle)))
        return rows.reshape(-1,3),faces

    def ribs(self,spine_y):
        h=self.height
        theta=np.linspace(0,np.pi,31)
        seventh_cartilage={}
        for index in range(12):
            z=h*(.812-index*self.spacing)
            width=h*self.width*(.58+.43*np.sin((index+1)*np.pi/17))
            depth=h*self.depth*(.55+.46*np.sin((index+2)*np.pi/18))
            end=1.0 if index<7 else (.89-.045*(index-7) if index<10 else .65-.14*(index-10))
            a=theta*end
            for side in (-1,1):
                line=np.column_stack((side*(width*np.sin(a)+h*.013*np.cos(a/2)**4),
                                      spine_y-depth*(1-np.cos(a)),
                                      z-h*self.drop*(1-np.cos(a))+.006*h*np.sin(a)))
                bend=np.linalg.norm(np.gradient(line,axis=0),axis=1)
                directions=np.gradient(line,axis=0)/bend[:,None]
                horizontal=np.column_stack((-directions[:,1],directions[:,0],np.zeros(len(a))))
                horizontal/=np.linalg.norm(horizontal,axis=1)[:,None]
                vertical=np.cross(directions,horizontal)
                # Tapered ovoid cross-section follows the curved shaft.
                radius=h*(.0027-.0008*(index/11))*(.72+.28*np.sin(a))
                phi=np.arange(10)*(2*np.pi/10)
                shell=line[:,None,:]+radius[:,None,None]*(np.cos(phi)[None,:,None]*horizontal[:,None,:]
                          +1.38*np.sin(phi)[None,:,None]*vertical[:,None,:])
                start=np.arange((len(a)-1)*10)
                nxt=(start//10)*10+(start+1)%10
                faces=np.vstack((np.column_stack((start,nxt,start+10)),
                                 np.column_stack((nxt,nxt+10,start+10))))
                yield shell.reshape(-1,3),faces
                if index<10:
                    endpoint=line[-1]
                    attach_y,attach_z=self.cartilage_anchor(min(index,6),spine_y)
                    connection=np.array((side*h*.008,attach_y,attach_z))
                    if index==6:
                        seventh_cartilage[side]=(connection,endpoint)
                    if index>=7:
                        inner,outer=seventh_cartilage[side]
                        connection=inner+(.22+.15*(index-7))*(outer-inner)
                    yield capsule(endpoint,connection,h*.0021)


def skeleton_parts(c,joints,thorax):
    for name,(_,a,b,radius) in joints.items():
        yield bone_group(name),capsule(a,b,radius*.56)
    _,spine,_,_=joints['spine.002']
    spine_y=spine[1]
    ribs=(*thorax.ribs(spine_y),thorax.sternum(spine_y))
    for v,f in ribs:
        if c.bone_distribution!=BONE_DEFAULT:
            rest=np.r_[0.,np.cumsum(BONE_HEIGHT)/SHARES]
            fitted=np.r_[0.,np.cumsum(c.bone_distribution[:len(BONE_HEIGHT)])/SHARES]
            v[:,2]=thorax.height*np.interp(v[:,2]/thorax.height,rest,fitted)
        yield 4,(v,f)


def skeleton_mesh(c,joints,thorax):
    return combine(mesh for _,mesh in skeleton_parts(c,joints,thorax))


@lru_cache(maxsize=12)
def sample_skeleton(sex,allocation):
    config=Config(sex=sex,height=163,bone_distribution=allocation)
    joints,_=character_joints(config)
    parts=list(skeleton_parts(config,joints,Thorax(config)))
    v,f=combine(mesh for _,mesh in parts)
    tags=np.concatenate([np.full(len(mesh[0]),group) for group,mesh in parts])
    return v,f,tags


def muscles_mesh(c,joints):
    parts=[]
    regional=np.asarray(c.muscle_distribution)/MUSCLE_DEFAULT
    groups={'upper_arm':5,'forearm':6,'thigh':7,'shin':8,'pelvis':4,'spine':3}
    for name,(_,a,b,r) in joints.items():
        if not name.startswith(('thigh','shin','upper_arm','forearm','pelvis','spine.00')) or name in ('spine.004','spine.005','spine.006'):
            continue
        axis=b-a
        lateral=np.sign(a[0])*r*.9
        offset=np.array((lateral,-r*.65,0.))
        group=2 if name in ('spine.002','spine.003') else groups[name.split('.')[0]]
        gain=np.sqrt(c.muscle/100*max(.025,regional[group]))
        parts.append(capsule(a+axis*.11+offset,b-axis*.16+offset,r*.66*gain))
        parts.append(capsule(a+axis*.16-offset*.55,b-axis*.21-offset*.67,r*.47*gain))
    for suffix in ('.L','.R'):
        _,ilium_a,ilium_b,_ = joints['pelvis'+suffix]
        _,hip,knee,_ = joints['thigh'+suffix]
        h = c.height/100
        behind = np.array((0.,h*.042,0.))
        origin = ilium_a + (ilium_b-ilium_a)*.76 + behind
        insertion = hip + (knee-hip)*.14 + behind*.85
        radius = h*.026*np.sqrt(glute_mass(c)/(.92 if c.sex=='female' else 1.16)*c.glutes/100*max(.025,regional[4]))
        parts.append(capsule(origin,insertion,radius))
    return combine(parts)

def skin_bulk(c, original, joints, faces, reference=None):
    v=original.copy()
    x,y,z=v.T
    h=c.height/100
    t=z/h
    total,_,muscle,_,_,fat,_,_=masses(c)
    waist = np.exp(-((t-.58)/.12)**2)
    hips = np.exp(-((t-.49)/.09)**2)
    limb = smooth(.13,.27,np.abs(x)/h)*smooth(.50,.72,t)
    body = smooth(.05,.13,t)*(1-smooth(.80,.93,t))
    extremities = smooth(.28,.39,np.abs(x)/h)*smooth(.50,.62,t)
    lean = (c.muscle/100-1)*(.14*body+.19*limb)
    x *= 1+lean*(1-extremities)
    y *= 1+lean*(1-extremities)
    # Integrate the subcutaneous layer over the supported skin. Its
    # assigned mass determines thickness above the lean envelope.
    triangles=v[faces]
    area_vectors=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    nodal_normals=np.column_stack([
        np.bincount(faces.ravel(),weights=np.repeat(axis,3),minlength=len(v))
        for axis in area_vectors.T
    ])
    normals=nodal_normals/np.maximum(np.linalg.norm(nodal_normals,axis=1,keepdims=True),1e-12)
    area=.5*np.linalg.norm(area_vectors,axis=1)
    _,hip,_,_=joints['thigh.L']
    cleft=(np.exp(-(x/(.013*h))**4)
           *np.exp(-(((z-hip[2])/h-.006)/.045)**4)
           *smooth(.013,.036,y/h))
    distribution=(.25+.70*waist+.50*hips)*body*(1-.52*limb)*(1-extremities)
    distribution*=1.-.86*cleft
    supported_area=area@distribution[faces].mean(axis=1)
    effective_volume=.67*(fat-.24*total)/911.
    v+=normals*(distribution*effective_volume/max(supported_area,1e-8))[:,None]
    if reference is not None or c.fat_distribution!=FAT_DEFAULT or c.muscle_distribution!=MUSCLE_DEFAULT:
        # A unit of budget moved into a region displaces the outer support
        # by its tissue volume divided by the supported surface area.
        regional_offset=np.zeros(len(v))
        for kind,allocation,baseline,mass,density,compliance in (
                ('fat',c.fat_distribution,FAT_DEFAULT,fat,911.,.67),
                ('muscle',c.muscle_distribution,MUSCLE_DEFAULT,muscle,1060.,.52)):
            field=regions(original,joints,kind)
            # Small structures share their regional budget. The added
            # thickness is carried chiefly by the surrounding soft tissue.
            support=(1.-.86*cleft)*(1.-.88*extremities)
            _,neck,_,_=joints['spine.006']
            support*=1.-smooth(neck[2]-.045*h,neck[2]-.006*h,z)
            unprotected=field
            field=unprotected*support[:,None]
            nodal_area=np.bincount(faces.ravel(),weights=np.repeat(area/3.,3),minlength=len(v))
            capacities=nodal_area@field
            if reference is None:
                fit=previous=capacities
            else:
                ref_vertices,ref_joints=reference
                ref_triangles=ref_vertices[faces]
                ref_area=.5*np.linalg.norm(np.cross(ref_triangles[:,1]-ref_triangles[:,0],
                                                     ref_triangles[:,2]-ref_triangles[:,0]),axis=1)
                ref_field=regions(ref_vertices,ref_joints,kind)
                previous=ref_area@ref_field[faces].mean(axis=1)
                fit=area@unprotected[faces].mean(axis=1)
            current,_=regional_budgets(allocation,baseline,fit,previous)
            change=(current-np.asarray(baseline)/SHARES)*(mass*compliance/density)
            displacement=field@(change/np.maximum(capacities,1e-8))
            regional_offset+=displacement
        # Rein in offset where skin spans tight folds or thin support.
        # Apply the limit to the combined load from both tissue layers.
        medial_fold=(1.-smooth(.023,.077,abs(x)/h)
                     )*np.exp(-(((z-hip[2])/h+.036)/.075)**4)
        thin=np.maximum.reduce((medial_fold,extremities,smooth(.80,.86,t)))
        limit=h*(.032-.024*thin)
        v+=normals*(limit*np.tanh(regional_offset/limit))[:,None]
    # Expand the posterior muscle envelope with a smooth taper into the
    # sacrum, lateral hip and upper thigh. The median cleft stays anchored.
    glute_x=np.abs(x)/h
    glute_z=(z-hip[2])/h
    envelope=np.exp(-((glute_x-.060)/.044)**2-((glute_z-.005)/.057)**2)
    posterior=smooth(.013,.063,y/h)
    midline=smooth(.003,.025,glute_x)
    delta=h*.067*((c.glutes/100)**(1/3)-1)*np.sqrt(c.muscle/100)
    y+=delta*envelope*posterior*midline
    # The median fascia tethers the skin into the natal cleft while
    # neighbouring tissue carries the glute and fat loads.
    y-=h*.010*cleft
    return v

# Visual presets specify unloaded tissue distribution and relative
# attachment. These are artist parameters, not measured material constants.
# Lateral attachment and left/right spacing are common across presets.
TISSUE_PRESETS = (
    (0.00, 1.35, 1.00),   # Round
    (0.58, 1.46, 0.94),   # Teardrop
    (0.92, 1.40, 0.87),   # Bell
    (-0.12, 2.15, 1.10),  # Conical
    (1.18, 1.54, 0.76),   # Relaxed
    (1.28, 1.70, 0.89),   # Ski slope
)

@lru_cache(maxsize=2)
def skeleton_reference(sex):
    with np.load(ASSETS/f'{sex}.npz') as data:
        z=data['vertices'][:,2]
        return z.min(),np.ptp(z),data['landmark_names'],data['landmarks']


@lru_cache(maxsize=2)
def arm_chain(sex):
    _,_,names,points=skeleton_reference(sex)
    x=dict(zip(names,np.abs(points[:,0])))
    chain=('shoulder.L_head','upper_arm.L_head','upper_arm.L_tail',
           'forearm.L_tail','f_middle.03.L_tail')
    return np.array((0.,*(x['joint_'+name] for name in chain)))


def character_joints(c):
    floor,stature,names,points=skeleton_reference(c.sex)
    landmarks=dict(zip(names,skin_coordinates(c,points,floor,stature)))
    return frame(c,landmarks),landmarks


@lru_cache(maxsize=4)
def draft_skeleton(config):
    joints,_=character_joints(config)
    return skeleton_mesh(config,joints,Thorax(config))


class CharacterMesh(tuple):
    """The existing export mesh tuple, with optional motion contact data."""

    def __new__(cls, mesh, underside_contact=None):
        result=super().__new__(cls,mesh)
        result.underside_contact=underside_contact
        return result


def generate(c, report, cancelled=lambda:False):
    if not feasible(c):
        raise ValueError('The configuration exceeds the body mass or chest envelope limit.')
    with np.load(ASSETS/f'{c.sex}.npz') as data:
        original=data['vertices']
        baseline=original[:,2].min()
        stature=np.ptp(original[:,2])
        vertices=skin_coordinates(c,original,baseline,stature)
        joints,named_landmarks=character_joints(c)
        weights=skinning(joints,data['weight_names'],data['weights'],vertices)
        faces=data['faces']
        uv=data['uv']
        regions=data['material_regions']
        # Lip skin is contiguous with the face; label its fitted anatomical footprint.
        centers=original[faces].mean(axis=1)
        mouth=original[faces[regions==8]].reshape(-1,3)
        z0=mouth[:,2].mean()
        lip=((centers[:,0]/.030)**2+((centers[:,2]-z0)/.012)**2<1.)
        lip &= centers[:,1]<mouth[:,1].min()+.012
        regions[(regions==0)&lip]=10
    thorax=Thorax(c)
    bones=skeleton_mesh(c,joints,thorax)
    report(22,'Skeleton',[(bones,PALETTE[0],1.)])
    if cancelled(): return None
    muscles=muscles_mesh(c,joints)
    report(47,'Muscle and attachments',[(bones,PALETTE[0],1.),(muscles,PALETTE[1],.61)])
    if cancelled(): return None
    reference=None
    if c.bone_distribution!=BONE_DEFAULT:
        neutral=replace(c,bone_distribution=BONE_DEFAULT)
        reference=(skin_coordinates(neutral,original,baseline,stature),character_joints(neutral)[0])
    bulk=skin_bulk(c,vertices,joints,faces,reference)
    report(68,'Solving soft tissue',[(bones,PALETTE[0],1.),(muscles,PALETTE[1],.67)])
    if cancelled(): return None
    underside_contact=None
    if c.sex=='female':
        from chest_mesh import rounded_chest
        joint_names=list(joints)
        arm_influence=weights[:,joint_names.index('upper_arm.L')]
        chest_joint=joint_names.index('spine.003')
        result = rounded_chest(bulk,faces,uv,weights,c.height/100,masses(c)[6],
                               arm_influence,chest_joint,named_landmarks['joint_breast.L_head'],c.fullness/100,
                               c.skin_stretch/100,TISSUE_PRESETS[c.profile],thorax,cancelled)
        if result is None:
            return None
        bulk,faces,uv,weights,underside_contact,source_faces = result
        regions=regions[source_faces]
    # Publish the completed surface together with its material classification.
    report(87,'Settled skin and rig',[(bones,PALETTE[0],1.)])
    if not np.isfinite(bulk).all():
        raise ValueError('The surface did not converge to finite coordinates.')
    if cancelled(): return None
    model=CharacterMesh((bulk.astype('f4'),faces,uv,joints,weights),underside_contact)
    model.material_regions=regions
    return model
