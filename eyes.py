"""Anatomical material regions and deterministic eye texture synthesis."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

COLOURS = {
    'brown': ('Brown', (.36,.20,.11)),
    'hazel': ('Hazel', (.49,.40,.20)),
    'amber': ('Amber', (.75,.48,.13)),
    'green': ('Green', (.31,.49,.32)),
    'blue': ('Blue', (.24,.47,.69)),
    'grey': ('Grey', (.47,.54,.59)),
    'dark': ('Dark brown', (.19,.10,.065)),
}


def material_coordinates(model):
    vertices,faces,*_=model
    regions=model.material_regions
    coordinates=np.zeros((len(vertices),3),dtype='f4')
    # Eye, mouth interior, lip skin and nails come from source material
    # regions, so their boundaries travel with the fitted and rigged mesh.
    solid=np.unique(faces[np.isin(regions,(7,8,9,10))])
    eyes=np.unique(faces[np.isin(regions,(3,4,5,6))])
    coordinates[solid,2]=1.
    coordinates[eyes,2]=2.
    pupil=np.unique(faces[regions==3])
    iris=np.unique(faces[regions==6])
    for sign in (-1,1):
        ids=eyes[sign*vertices[eyes,0]>0]
        if not len(ids):
            continue
        centres=pupil[sign*vertices[pupil,0]>0]
        rim=iris[sign*vertices[iris,0]>0]
        centre=vertices[centres if len(centres) else ids][:,(0,2)].mean(axis=0)
        if len(rim):
            radius=np.linalg.norm(vertices[rim][:,(0,2)]-centre,axis=1).max()
        else:
            radius=.43*np.ptp(vertices[ids,0])
        coordinates[ids,:2]=.5+.225*(vertices[ids][:,(0,2)]-centre)/max(radius,1e-5)
    return coordinates


def eye_atlas(key, detailed=False):
    """RGBA sRGB texture projected onto the fitted eyeball's frontal plane."""
    size=512 if detailed else 128
    t=(np.arange(size,dtype=np.float32)+.5)/size-.5
    x,y=np.meshgrid(t,t)
    radius=np.hypot(x,y)/.225
    theta=np.arctan2(y,x)
    pupil=.30
    iris=np.array(COLOURS[key][1])
    sclera=np.array((.96,.944,.91))
    rgb=np.broadcast_to(sclera,(size,size,3)).copy()
    iris_mask=radius<=1.
    pupil_mask=radius<=pupil
    rgb[iris_mask]=iris
    rgb[pupil_mask]=(.025,.022,.021)
    if detailed:
        rng=np.random.default_rng(42)
        # Sample stochastic polar fields, giving the stromal fibres
        # long radial coherence but different widths, colours and branches.
        angular=(theta+np.pi)/(2*np.pi)*512
        radial=np.clip(radius,0,1)*127
        def polar_noise(width,depth):
            field=gaussian_filter(rng.standard_normal((128,512)),(depth,width),mode=('nearest','wrap'))
            field/=max(field.std(),1e-6)
            return map_coordinates(field,(radial,angular%512),order=1,mode='grid-wrap')
        coarse=polar_noise(7,12)
        fine=polar_noise(.7,13)
        medium=polar_noise(2.0,5)
        knots=polar_noise(3.,2.)
        ring=.46+.037*np.sin(13*theta+1.4)+.016*coarse
        collarette=np.exp(-((radius-ring)/.072)**2)
        furrows=np.sin(62*radius+2.1*coarse+medium)*np.clip((radius-.59)/.45,0,1)
        limbus=np.clip((radius-.81)/.19,0,1)**1.2
        limbus*=.87+.13*np.clip(coarse,-1,1)
        crypts=np.clip((knots-.75)*.13,0,.23)*np.exp(-((radius-.48)/.19)**2)
        shade=np.clip(1.+.14*coarse+.12*fine+.11*medium+.08*furrows
                      +.16*collarette-.51*limbus-crypts,.29,1.48)
        pigment=np.clip(.14*collarette+.035*coarse+.025*medium,0,.22)
        rgb[iris_mask]=(iris*shade[iris_mask,None]+pigment[iris_mask,None]*np.array((.58,.30,.08)))
        # Scattered, branching superficial vessels fade before the limbus.
        # The sclera retains its slight warm tint and local mottling.
        edge=np.clip((radius-1.)/1.4,0,1)
        veins=np.zeros_like(radius)
        for angle in rng.uniform(-np.pi,np.pi,22):
            length=rng.uniform(.30,1.15)
            curve=angle+.055*np.sin(6.5*radius+rng.uniform(0,6.28))+.04*np.sin(13*radius)
            distance=np.arctan2(np.sin(theta-curve),np.cos(theta-curve))
            start=1.12+length
            strength=np.clip((radius-start)/.25,0,1)*rng.uniform(.16,.65)
            veins=np.maximum(veins,np.exp(-(distance/.010)**2)*strength)
            branch=curve+.08*np.maximum(radius-start-.20,0)
            distance=np.arctan2(np.sin(theta-branch),np.cos(theta-branch))
            veins=np.maximum(veins,np.exp(-(distance/.006)**2)*strength*.5)
        redness=edge*(.11+.40*veins)
        whites=sclera-redness[:,:,None]*np.array((.015,.29,.31))
        rgb[~iris_mask]=whites[~iris_mask]
        rgb[pupil_mask]=(.012,.011,.013)
    return np.ascontiguousarray(np.round(np.clip(np.dstack((rgb,np.ones_like(radius))),0,1)*255),dtype='u1')
