"""Mass budgets and anatomical regions for the tissue build."""
import numpy as np

SHARES = 1000
FAT = ('Head and neck', 'Chest and upper back', 'Waist and abdomen', 'Hips and glutes',
       'Upper arms', 'Forearms and hands', 'Thighs', 'Lower legs and feet')
MUSCLE = ('Neck', 'Shoulders', 'Chest and upper back', 'Core and lower back',
          'Glutes', 'Upper arms', 'Forearms and hands', 'Thighs', 'Lower legs and feet')
FAT_DEFAULT = (35, 190, 235, 205, 60, 35, 170, 70)
MUSCLE_DEFAULT = (30, 75, 180, 105, 110, 70, 50, 245, 135)


BONES = ('Feet', 'Lower legs', 'Thighs', 'Pelvis', 'Torso and ribs', 'Head and neck',
         'Shoulders', 'Upper arms', 'Forearms', 'Hands')
BONE_HEIGHT = (45, 235, 220, 100, 210, 190)
BONE_DEFAULT = (*BONE_HEIGHT, 100, 100, 100, 100)


def bone_allocation(shares, index, value):
    if index >= len(BONE_HEIGHT):
        return shares[:index] + (value,) + shares[index+1:]
    lower=[round(.78*share) for share in BONE_HEIGHT]
    upper=[round(1.22*share) for share in BONE_HEIGHT]
    values=list(shares[:len(BONE_HEIGHT)])
    values[index]=value
    difference=sum(values)-SHARES
    direction=1 if difference>0 else -1
    bounds=lower if direction>0 else upper
    others=[i for i in range(len(values)) if i!=index]
    while difference:
        available=[i for i in others if (values[i]-bounds[i])*direction>0]
        if not available:
            return shares
        for i in available:
            values[i]-=direction
            difference-=direction
            if not difference:
                break
    return (*values,*shares[len(BONE_HEIGHT):])


def bone_group(name):
    prefix=name.split('.')[0]
    if prefix in ('foot','toe'):
        return 0
    if prefix=='shin':
        return 1
    if prefix=='thigh':
        return 2
    if prefix=='pelvis':
        return 3
    if prefix=='spine':
        return 5 if name in ('spine.004','spine.005','spine.006') else 4
    return {'shoulder':6,'upper_arm':7,'forearm':8}.get(prefix,9)


def regional_budgets(allocation, baseline, fit, reference):
    default=np.asarray(baseline,dtype=float)*fit/np.maximum(reference,1e-8)
    default/=default.sum()
    current=default*np.asarray(allocation)/baseline
    return current/current.sum(),default


def reallocate(shares, index, value):
    """Move exact budget units, taking or giving equally where possible."""
    values=list(shares)
    value=max(0,min(SHARES,int(value)))
    delta=value-values[index]
    values[index]=value
    others=[i for i in range(len(values)) if i!=index]
    while delta>0:
        sources=[i for i in others if values[i]>0]
        take=max(1,delta//len(sources))
        for i in sources:
            amount=min(values[i],take,delta)
            values[i]-=amount
            delta-=amount
    if delta<0:
        each,leftover=divmod(-delta,len(others))
        for order,i in enumerate(others):
            values[i]+=each+(order<leftover)
    return tuple(values)


def ramp(low,high,value):
    unit=np.clip((value-low)/(high-low),0.,1.)
    return unit*unit*(3.-2.*unit)


def regions(vertices,joints,kind):
    """Partition the supported surface into smoothly overlapping regions."""
    height=max(float(np.ptp(vertices[:,2])),.5)
    x,y,z=(vertices-[0,0,vertices[:,2].min()]).T/height
    ax=np.abs(x)
    _,shoulder,_,_=joints['upper_arm.L']
    _,elbow,_,_=joints['forearm.L']
    shoulder_x,elbow_x=abs(shoulder[0])/height,abs(elbow[0])/height
    # The anatomical build uses outstretched arms. Arms are classified
    # before vertical body bands so their distal sections retain ownership.
    arm=ramp(shoulder_x-.022,shoulder_x+.041,ax)*ramp(.62,.72,z)
    lower_arm=ramp(elbow_x-.028,elbow_x+.029,ax)
    core=1.-arm
    head=ramp(.813,.865,z)
    upper=ramp(.622,.684,z)
    waist=ramp(.510,.563,z)
    hips=ramp(.426,.499,z)
    knee=ramp(.252,.301,z)
    legs=core*(1.-hips)
    if kind=='fat':
        fields=(core*head,core*(1.-head)*upper,core*(1.-upper)*waist,
                core*(1.-waist)*hips,arm*(1.-lower_arm),arm*lower_arm,
                legs*knee,legs*(1.-knee))
    else:
        shoulder_cap=ramp(.055,.10,ax)*ramp(.699,.774,z)*(1.-head)
        upper_arm=arm*(1.-lower_arm)
        deltoid=shoulder_cap*core+upper_arm*(1.-ramp(shoulder_x+.037,shoulder_x+.095,ax))
        torso=core*(1.-shoulder_cap)
        fields=(core*head,deltoid,torso*(1.-head)*upper,torso*(1.-upper)*waist,
                core*(1.-waist)*hips,arm*(1.-lower_arm)-deltoid+shoulder_cap*core,
                arm*lower_arm,legs*knee,legs*(1.-knee))
    fields=np.maximum(np.column_stack(fields),0.)
    return fields/np.maximum(fields.sum(axis=1,keepdims=True),1e-10)


def breast_region(vertices, joints, supported=None):
    """Identify the front tissue area for the female cup control."""
    chest=joints['spine.003'][1]
    h=float(np.ptp(vertices[:,2]))
    x,y,z=vertices.T
    offset=(z-chest[2])/h
    lateral=np.abs(x)/h
    front=ramp(.047,.073,-y/h)
    envelope=front*(1.-ramp(.101,.148,lateral))*ramp(-.13,-.08,offset)
    envelope*=1.-ramp(.018,.057,offset)
    if supported is not None:
        envelope=np.maximum(envelope,supported*(1.-ramp(.10,.16,lateral)))
    return envelope
