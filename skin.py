"""Rest-space skin design, interactive feature stamps, and material baking."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

# Natural sRGB complexions, interpolated along a continuous palette.
PALETTE = np.array([
    (.98,.91,.86), (.90,.77,.68), (.78,.60,.49), (.65,.43,.31),
    (.48,.29,.19), (.32,.19,.13), (.18,.105,.078), (.075,.045,.035)
])
DEFAULT_TONE = 29
FEATURES = {'freckles':'Freckle patch','mole':'Mole','scar':'Scar',
            'birthmark':'Birthmark','blush':'Redness','spots':'Blemishes'}


def natural_colour(value):
    return tuple(np.interp(value/100,np.linspace(0,1,len(PALETTE)),channel)
                 for channel in PALETTE.T)


def linear_colour(colour):
    return np.asarray(colour,dtype=float)**2.2


@dataclass(frozen=True)
class Stamp:
    kind: str
    centre: tuple
    normal: tuple
    diameter: float


def complexion(model,config,colour,freckles,stamps,detail=False,progress=None,cancelled=lambda:False,
               scalp_mask=None,feature_mask=None):
    vertices,_,_,joints,_=model
    x,y,z=vertices.T
    h=config.height/100
    _,head,crown,_=joints['spine.006']
    scale=max(crown[2]-head[2],.1)
    hx,hy,hz=((vertices-head)/scale).T
    front=np.clip((-hy-.12)/.26,0.,1.)
    cheek=front*np.exp(-((abs(hx)-.26)/.18)**2-((hz-.34)/.25)**2)
    nose=front*np.exp(-(hx/.20)**2-((hz-.35)/.20)**2)
    base=linear_colour(colour)
    colour_map=np.broadcast_to(base,(len(vertices),3)).copy()
    roughness=np.full(len(vertices),.48)
    def report(n,label):
        if progress:
            progress(n,label)
        if cancelled():
            raise InterruptedError()
    report(5,'Mapping pigmentation to skin')
    if detail:
        ear=np.exp(-((abs(hx)-.48)/.14)**2-((hz-.30)/.27)**2-((hy-.06)/.31)**2)
        lips=front*np.exp(-(hx/.18)**4-((hz-.045)/.051)**2)
        warmth=.18*cheek+.19*ear+.20*nose+.42*lips
        for suffix in ('L','R'):
            for name,width,amount in (('forearm',.032,.14),('shin',.039,.12)):
                point=joints[name+'.'+suffix][1]
                warmth+=amount*np.exp(-np.sum((vertices-point)**2,axis=1)/(width*h)**2)
        variation=.018*np.sin(97*x+61*y)*np.sin(82*z-37*y)
        variation+=.012*np.sin(213*x-113*z)*np.sin(173*y+139*x)
        if scalp_mask is not None:
            warmth*=1.-scalp_mask
            variation*=1.-scalp_mask
        colour_map*=1+variation[:,None]-warmth[:,None]*np.array((.10,.35,.39))
        roughness+=.045*np.cos(71*x-59*z)*np.sin(87*y+38*z)-.11*lips
    report(25,'Generating regional freckles')
    rng=np.random.default_rng(73021)
    noise=rng.random(len(vertices))
    if detail:
        # Ephelides cluster on sun-exposed areas. Keep a lower baseline
        # everywhere else, with more on the face, shoulders, arms and shins.
        shoulder=np.exp(-((z/h-.79)/.10)**2)*np.clip(abs(x)/(.16*h),0,1)
        arm=np.clip((abs(x)/h-.075)/.17,0,1)*np.clip((z/h-.45)/.22,0,1)
        upper=np.exp(-((z/h-.78)/.11)**2)*.65
        shin=np.exp(-((z/h-.18)/.16)**2)*.45
        face=np.clip(cheek+nose,0,1)
        exposure=np.maximum.reduce((.17+np.zeros_like(z),.90*shoulder,.9*arm,upper,shin,face))
        distribution=np.clip(exposure*freckles,0,1)
    else:
        distribution=np.full(len(vertices),freckles)
    if feature_mask is not None:
        feature_mask[:]=distribution
    report(40,'Applying painted skin features')
    tree=cKDTree(vertices) if stamps else None
    for index,stamp in enumerate(stamps):
        centre=np.asarray(stamp.centre)
        axis=np.asarray(stamp.normal)
        radius=stamp.diameter/2
        ids=np.asarray(tree.query_ball_point(centre,radius),dtype=np.intp)
        if not len(ids):
            continue
        delta=vertices[ids]-centre
        distance=np.linalg.norm(delta,axis=1)
        depth=delta@axis
        falloff=np.clip(1-distance/max(radius,1e-5),0,1)
        falloff*=np.exp(-(depth/max(radius*.38,.003))**2)
        if stamp.kind=='freckles':
            if feature_mask is not None:
                patch=np.clip(falloff*4,0,1)
                feature_mask[ids]=np.maximum(feature_mask[ids],patch)
            else:
                effect=falloff*np.clip((noise[ids]-.56)*3.,0,1)
                colour_map[ids]*=1.-effect[:,None]*np.array((.42,.56,.65))
        elif stamp.kind=='mole':
            effect=np.exp(-(distance/max(radius*.16,.002))**2)*falloff
            colour_map[ids]*=1.-effect[:,None]*np.array((.65,.80,.84))
            roughness[ids]-=effect*.08
        elif stamp.kind=='scar':
            tangent=np.cross(axis,(0,0,1))
            if np.linalg.norm(tangent)<.1:
                tangent=np.cross(axis,(1,0,0))
            tangent/=np.linalg.norm(tangent)
            across=delta@tangent
            effect=falloff*np.exp(-(across/max(radius*.09,.001))**2)
            colour_map[ids]=colour_map[ids]*(1.-.20*effect[:,None])+effect[:,None]*np.array((.12,.047,.042))
            roughness[ids]-=effect*.13
        elif stamp.kind=='birthmark':
            effect=falloff**.65*(.65+.35*np.sin(125*x[ids]+213*z[ids])**2)
            colour_map[ids]*=1.-effect[:,None]*np.array((.25,.47,.50))
        elif stamp.kind=='blush':
            colour_map[ids]*=1.-falloff[:,None]*np.array((.03,.25,.29))
        elif stamp.kind=='spots':
            effect=falloff*np.clip((noise[ids]-.76)*5,0,1)
            colour_map[ids]*=1.-effect[:,None]*np.array((.12,.38,.42))
            roughness[ids]+=effect*.07
        if index%5==0:
            report(40+int(20*(index+1)/max(1,len(stamps))),'Applying painted skin features')
    special=getattr(model,'material_coordinates',None)
    if special is not None:
        selected=special[:,2]==1
        colour_map[selected]=linear_colour(1.-np.asarray(colour))
        roughness[selected]=.48
        if detail and feature_mask is not None:
            feature_mask[special[:,2]>0]=0.
    result=np.ascontiguousarray(np.column_stack((np.clip(colour_map,0,1),
                                                  np.clip(roughness,.25,.78))),dtype='f4')
    report(65,'Preparing skin material')
    return result


def bake_skin(model,config,colour,freckles,stamps,scalp_mask,progress,cancelled):
    mask=np.zeros(len(model[0]),dtype='f4')
    pigment=complexion(model,config,colour,freckles,stamps,True,progress,cancelled,scalp_mask,mask)
    if scalp_mask is not None:
        mask*=1.-scalp_mask
    tile=skin_tile(progress,cancelled)
    return pigment,tile,mask


def skin_tile(progress=lambda *_:None,cancelled=lambda:False):
    # Tileable, high-resolution microstructure in metric rest coordinates.
    # Channels: melanin modulation, roughness variation, pore height, freckle pattern.
    rng=np.random.default_rng(7314)
    size=1024
    raw=rng.random((size,size),dtype=np.float32)
    detail=gaussian_filter(raw,.85,mode='wrap')
    detail=(detail-detail.min())/max(1e-6,np.ptp(detail))
    progress(74,'Baking pore and fine skin relief')
    if cancelled():
        raise InterruptedError()
    grain=gaussian_filter(rng.random((size,size),dtype=np.float32),3.2,mode='wrap')
    signal=np.clip(.5+(grain-.5)*3,0,1)
    progress(85,'Baking pigment and roughness detail')
    if cancelled():
        raise InterruptedError()
    spots=np.zeros((size,size),dtype='f4')
    for _ in range(1500):
        cy,cx=rng.integers(0,size,2)
        radius=rng.uniform(2.0,10.0)
        extent=int(np.ceil(radius*2.4))
        offset=np.arange(-extent,extent+1)
        ry,rx=np.meshgrid(offset,offset,indexing='ij')
        patch=np.exp(-((rx/radius)**2+(ry/(radius*rng.uniform(.65,1.35)))**2)*1.8)
        patch*=rng.uniform(.36,1.)
        indices=np.ix_((cy+offset)%size,(cx+offset)%size)
        spots[indices]=np.maximum(spots[indices],patch)
    image=np.stack((signal,np.clip(.55+.27*(detail-.5),0,1),detail,spots),axis=2)
    tile=np.ascontiguousarray(np.round(image*255),dtype=np.uint8)
    progress(96,'Finalising skin material maps')
    return tile


@lru_cache(maxsize=1)
def preview_tile():
    return skin_tile()


def skin_texture(model,config,scalp_mask=None):
    """Compatibility entry point for offline generation scripts."""
    return complexion(model,config,natural_colour(DEFAULT_TONE),0,(),True,scalp_mask=scalp_mask)
