"""Procedural rig posing with bounded passive soft-tissue contact."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix

from engine import masses

POSES = (('tpose','T-pose'),('stand','Standing'),('hips','Hands on hips'))
GAITS = (('male_walk','Male walk'),('female_walk','Female walk'),
         ('male_run','Male run'),('female_run','Female run'))
LABELS = dict(POSES+GAITS)
GAIT_KEYS = frozenset(dict(GAITS))


def gait_period(key):
    if key=='female_walk':
        return 1.28
    return .69 if key.endswith('_run') else 1.2


def unit(vector):
    return vector/max(np.linalg.norm(vector),1e-9)


def rotation(axis, angle):
    x,y,z=unit(axis)
    cross=np.array(((0,-z,y),(z,0,-x),(-y,x,0)))
    return np.eye(3)+np.sin(angle)*cross+(1-np.cos(angle))*(cross@cross)


def align(source, target):
    a,b=unit(source),unit(target)
    cross=np.cross(a,b)
    sine=np.linalg.norm(cross)
    cosine=np.clip(a@b,-1.,1.)
    if sine<1e-8:
        axis=np.eye(3)[np.argmin(abs(a))]
        return rotation(np.cross(a,axis),np.pi) if cosine<0 else np.eye(3)
    return rotation(cross,np.arctan2(sine,cosine))


def two_link(start, target, first, second, pole):
    """Solve an elbow or knee while preserving the two bone lengths."""
    direction=unit(target-start)
    distance=np.clip(np.linalg.norm(target-start),abs(first-second)+.0001,first+second-.0001)
    along=(first**2-second**2+distance**2)/(2*distance)
    bend=unit(pole-direction*(pole@direction))
    middle=start+along*direction+np.sqrt(max(first**2-along**2,0.))*bend
    return middle,start+distance*direction


def local_influence(values, threshold, span):
    blend=np.clip((values-threshold)/span,0.,1.)
    return blend*blend*(3-2*blend)


def segment_contact(points, start, end):
    axis=end-start
    fraction=np.clip(np.sum((points-start)*axis,axis=1)/(axis@axis),0.,1.)
    return points-start-fraction[:,None]*axis, fraction


def patch_volume(vertices, faces, origin):
    """Signed volume enclosed by the patch and its fan to the chest wall."""
    a,b,c=(vertices[faces]-origin).transpose(1,0,2)
    return np.einsum('ij,ij->',a,np.cross(b,c))/6.



@dataclass(frozen=True)
class TissuePatch:
    side: float
    members: np.ndarray
    centre: np.ndarray
    backing: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    pressure_weight: np.ndarray
    volume: float


class MotionRig:
    def __init__(self, model, config):
        self.vertices,self.faces,_,self.joints,weights=model
        self.names=list(self.joints)
        self.index={name:i for i,name in enumerate(self.names)}
        self.height=config.height/100
        self.phase_time=0.
        self.mass=masses(config)[6]*.96
        self.tissue_mobility=.24+.76*float(local_influence(self.mass,.16,.67))
        natural_hz=2.30*(max(self.mass,.42)/.77)**-.19
        fullness=np.sqrt(config.fullness/100)
        stretch=np.sqrt(config.skin_stretch/100)
        self.tissue_frequency=2*np.pi*natural_hz*fullness/stretch
        bone_ids=np.argpartition(weights,-4,axis=1)[:,-4:]
        skin_weights=np.take_along_axis(weights,bone_ids,axis=1)
        skin_weights/=np.maximum(skin_weights.sum(axis=1,keepdims=True),1e-8)
        self.influences=[]
        for bone in range(len(self.names)):
            vertices,columns=np.nonzero((bone_ids==bone)&(skin_weights>0.))
            self.influences.append((vertices,skin_weights[vertices,columns,None].astype('f4')))
        x,y,z=self.vertices.T
        self.flanks={}
        self.palms={}
        for suffix,side in (('L',1),('R',-1)):
            hip=self.joints['thigh.'+suffix][1]
            flank=np.flatnonzero((side*x>.046*self.height)
                                 & (abs(z-hip[2])<.220*self.height)
                                 & (abs(x)<.32*self.height))
            self.flanks[suffix]=(self.vertices[flank],bone_ids[flank],skin_weights[flank])
            hand=self.joints['hand.'+suffix]
            digits=('hand.', 'thumb.', 'f_')
            indices=[index for name,index in self.index.items()
                     if name.startswith(digits) and name.endswith('.'+suffix)]
            palm=self.vertices[weights[:,indices].sum(axis=1)>.50]-hand[1]
            self.palms[suffix]=palm[::max(1,len(palm)//340)]
        chest=weights[:,self.index['spine.003']]
        if config.sex=='female':
            self.soft_weight=(local_influence(chest,.31,.5)
                *local_influence(-y,.006,.061)
                *local_influence(abs(x),.012,.045)
                *local_influence(z,.52*self.height,.10*self.height)
                *local_influence(-z,-.822*self.height,.065*self.height))
        else:
            self.soft_weight=np.zeros(len(x))
        self.underside=np.empty(0,dtype='i4')
        contact=getattr(model,'underside_contact',None)
        if contact is not None:
            below_root,tissue_share,self.wall_indices,self.wall_normals,rest_gap=contact
            # Torso and breast both carry the chest bone. Below the
            # attachment, only the reconstructed breast surface is mobile.
            tissue=local_influence(tissue_share,.36,.58)
            # Keep motion pressure off the actual torso. The former
            # height-only taper pulled a band of torso vertices between
            # the fixed abdominal wall and the breast.
            free_root=local_influence(rest_gap,.001,.048)
            support=below_root+(1.-below_root)*free_root
            self.soft_weight=tissue*(below_root+(1.-below_root)*self.soft_weight*support)
            rigid=below_root[self.wall_indices]>.999
            self.wall_indices=self.wall_indices[rigid]
            self.wall_normals=self.wall_normals[rigid]
            self.soft_weight[self.wall_indices]=0.
        if contact is not None:
            # The fascia transfers load through connected skin. Relax the
            # boundary weights over the surface graph so the pressure and
            # swing do not hinge along one row of extracted triangles.
            levels=(below_root>.40)&(below_root<.60)
            root=np.median(z[levels]) if levels.any() else np.max(z[below_root>.5],initial=0.)
            band=np.flatnonzero(abs(z-root)<.065*self.height)
            if len(band):
                lookup=np.full(len(z),-1,dtype='i4')
                lookup[band]=np.arange(len(band))
                edges=self.faces[:,[0,1,1,2,2,0]].reshape(-1,2)
                edges=lookup[edges]
                edges=edges[(edges>=0).all(axis=1)]
                source,target=np.concatenate((edges,edges[:,::-1])).T
                graph=coo_matrix((np.ones(len(source),'f4'),(source,target)),
                                 shape=(len(band),len(band))).tocsr()
                degree=np.maximum(np.asarray(graph.sum(1)).ravel(),1.)
                original=self.soft_weight[band].copy()
                sewn=original.copy()
                fixed=np.isin(band,self.wall_indices)
                for _ in range(96):
                    sewn=.36*sewn+.64*(graph@sewn)/degree
                    sewn[fixed]=0.
                transition=(1.-local_influence(abs(z[band]-root),.038*self.height,.023*self.height))
                self.soft_weight[band]=original+(sewn-original)*transition
        self.soft=np.flatnonzero(self.soft_weight>.003)
        if contact is not None and len(self.wall_indices)>=4:
            mobility=below_root[self.soft]*tissue[self.soft]
            self.underside=np.flatnonzero((mobility>.05)&(rest_gap[self.soft]<.15))
            self.underside_mobility=mobility[self.underside]
            wall_lookup=np.full(len(self.vertices),-1,dtype='i4')
            wall_lookup[self.wall_indices]=np.arange(len(self.wall_indices))
            wall_faces=wall_lookup[self.faces]
            self.wall_faces=wall_faces[(wall_faces>=0).all(axis=1)]
            neighbours=[[] for _ in self.wall_indices]
            for face,indices in enumerate(self.wall_faces):
                for index in indices:
                    neighbours[index].append(face)
            if len(self.wall_faces):
                width=max(map(len,neighbours))
                self.wall_neighbours=np.array([
                    np.pad(ids,(0,width-len(ids)),constant_values=-1)
                    for ids in (np.asarray(row,dtype='i4') for row in neighbours)])
        # Load transfers from the mobile bulk into its fixed upper attachment.
        lateral = abs(x[self.soft])
        self.tissue_side = np.where(x[self.soft]>=0.,1.,-1.)
        self.mobile_inner = local_influence(lateral,.004,.045)
        self.bounce_weight=np.minimum(1.,1.38*self.soft_weight)*local_influence(-z,-.810*self.height,.119*self.height)
        # The upper/lateral pectoral fascia follows the shoulder girdle
        # more closely than the sternum, lower footprint or free breast.
        self.pectoral_yaw=np.zeros((len(self.soft),3))
        self.pectoral_roll=np.zeros_like(self.pectoral_yaw)
        if len(self.soft):
            points=self.vertices[self.soft]
            for suffix,side in (('L',1.),('R',-1.)):
                anchor=self.joints['shoulder.'+suffix][1]
                width=abs(self.joints['upper_arm.'+suffix][1][0]-anchor[0])
                lateral=local_influence(side*(points[:,0]-anchor[0]),.04*width,.80*width)
                superior=local_influence(points[:,2],anchor[2]-.21*self.height,.17*self.height)
                # Existing clavicle weights already carry part of this skin.
                weight=lateral*superior*chest[self.soft]
                if contact is not None:
                    weight*=1.-below_root[self.soft]
                lever=points-anchor
                self.pectoral_yaw+=weight[:,None]*np.cross((0.,0.,1.),lever)
                self.pectoral_roll+=weight[:,None]*np.cross((0.,1.,0.),lever)
        self.tissue_patches=[]
        if len(self.soft):
            affected=np.zeros(len(x),dtype=bool)
            affected[self.soft]=True
            region=self.faces[affected[self.faces].any(axis=1)]
            for side in (-1.,1.):
                members=self.tissue_side==side
                points=self.vertices[self.soft[members]]
                centre=np.average(points,axis=0,weights=self.bounce_weight[self.soft[members]]**2)
                faces=region[(side*x[region]>=0.).all(axis=1)]
                indices,faces=np.unique(faces,return_inverse=True)
                # Let free anterior tissue take up pressure from a shape
                # change. The attachment and medial contact remain fixed.
                relief=self.bounce_weight[indices]**1.12
                relief*=affected[indices]*local_influence(abs(x[indices]),.012,.045)
                relief*=local_influence(-y[indices],.044,.063)
                wall=centre.copy()
                wall[1]=self.joints['spine.003'][1][1]-.028*self.height
                faces=faces.reshape(-1,3)
                volume=patch_volume(self.vertices[indices],faces,wall)
                self.tissue_patches.append(TissuePatch(side,members,centre,wall,indices,faces,relief,volume))

        self.compliant_contact=config.sex=='female' and self.mass>1.2
        self.swing_load=float(local_influence(self.mass,1.2,2.9))
        self.radius={}
        self.clearance_radius={}
        for name in ('upper_arm.L','upper_arm.R','forearm.L','forearm.R','hand.L','hand.R'):
            _,a,b,bone_radius=self.joints[name]
            direction=b-a
            relative=self.vertices-a
            axial=relative@direction/(direction@direction)
            interior=(axial>.22)&(axial<.78)&(weights[:,self.index[name]]>.58)
            samples=relative[interior]-axial[interior,None]*direction
            diameter=np.linalg.norm(samples,axis=1)
            self.radius[name]=float(np.percentile(diameter,72)) if len(diameter) else bone_radius*1.5
            self.clearance_radius[name]=float(np.percentile(diameter,94)) if len(diameter) else self.radius[name]
        self.feet=np.flatnonzero(z<.063*self.height)

    def reset(self):
        self.phase_time=0.

    def compress_chest(self, soft, segments, side, suffix, weights):
        """Spread lateral contact into the compliant tissue around each obstacle."""
        h=self.height
        direction=np.array((-.80*side,-.60,0.))
        guard=local_influence(weights,.14,.52)
        lateral=local_influence(side*soft[:,0],0.,.105*h)
        first_z=soft[:,2].min()
        levels=(soft[:,2]-first_z)/(.009*h)
        sections=np.floor(levels).astype(int)
        pressure=np.zeros(sections.max()+1)
        for limb in ('upper_arm','forearm','hand'):
            name=limb+'.'+suffix
            start,end=segments[name]
            delta,along=segment_contact(soft,start,end)
            radius=self.clearance_radius[name]+.0045*h
            if limb=='upper_arm':
                radius=radius*local_influence(along,.08,.26)
            ray=np.sum(delta*direction,axis=1)
            across=np.sum(delta*delta,axis=1)-ray**2
            margin=radius**2-across
            exit_length=np.sqrt(np.maximum(0.,margin))-ray
            contact=(margin>0.)&(exit_length>0.)
            np.maximum.at(pressure,sections[contact],(exit_length*guard)[contact])
        if pressure.max()>.0001:
            bands=np.arange(len(pressure))
            distance=bands[:,None]-bands
            envelope=np.max(pressure*np.exp(-.5*(distance/3.2)**2),axis=1)
            envelope=gaussian_filter1d(envelope,1.2,mode='nearest')
            demand=np.interp(levels-.5,bands,envelope)
            shift=np.minimum(1.12*demand,.095*h)
            bulk=np.minimum(1.,2.2*guard)*lateral
            # Pin the medial attachment and compress the curved outer span.
            # The warp increases gradually from the root to the free surface.
            inward=np.minimum(.89*shift,.060*h)*bulk
            front=local_influence(-soft[:,1],.004*h,.064*h)
            soft[:,0]-=side*inward
            soft[:,1]-=(.88*shift+.17*pressure.max())*front*bulk
        return soft

    def posed_flank(self,suffix,rotations,translations,root,origin):
        points,ids,weights=self.flanks[suffix]
        known=ids<len(rotations)
        ids=np.minimum(ids,len(rotations)-1)
        weights=weights*known
        weights/=np.maximum(weights.sum(axis=1,keepdims=True),1e-8)
        mapped=np.einsum('nkij,nj->nki',rotations[ids],points)+translations[ids]
        flank=(np.einsum('nk,nki->ni',weights,mapped)-origin)@root
        side=1 if suffix=='L' else -1
        # Keep the outside edge of the currently posed hip and thigh.
        cell=np.floor(flank[:,1:]/.005).astype(int)
        order=np.argsort(-side*flank[:,0])
        _,first=np.unique(cell[order],axis=0,return_index=True)
        surface=flank[order[first]]
        return surface,cKDTree(surface[:,1:])

    @staticmethod
    def flank_edge(flank,points):
        surface,tree=flank
        distance,indices=tree.query(points[:,1:],k=6)
        weight=1./np.maximum(distance,.003)**2
        edge=(surface[indices,0]*weight).sum(axis=1)/weight.sum(axis=1)
        return edge,distance[:,0]

    def palm_frame(self,suffix,direction,normal):
        _,start,end,_=self.joints['hand.'+suffix]
        across=self.joints['f_index.01.'+suffix][1]-self.joints['f_pinky.01.'+suffix][1]
        rest_axis=unit(end-start)
        rest_normal=unit(np.cross(rest_axis,across))
        if rest_normal[2]>0:
            rest_normal=-rest_normal
        axis=unit(direction)
        target_normal=unit(normal-axis*(normal@axis))
        rest=np.column_stack((rest_axis,np.cross(rest_normal,rest_axis),rest_normal))
        posed=np.column_stack((axis,np.cross(target_normal,axis),target_normal))
        return posed@rest.T

    def arm_for_flank(self,suffix,head,target,pole,upper,lower,hips,root,origin,swing,flank):
        side=1 if suffix=='L' else -1
        contact_target=(target-origin)@root
        if hips:
            edge,_=self.flank_edge(flank,contact_target[None])
            contact_target[0]=edge[0]+side*.004
            target=origin+root@contact_target
        forearm=self.joints['forearm.'+suffix]
        local_palm=self.palms[suffix]
        for _ in range(6):
            middle,end=two_link(head,target,upper,lower,pole)
            if hips:
                delta=.019*self.height
                probes=np.stack((contact_target+[0,delta,0],contact_target-[0,delta,0],
                                 contact_target+[0,0,delta],contact_target-[0,0,delta]))
                edges,_=self.flank_edge(flank,probes)
                slope_y,slope_z=np.clip((edges[::2]-edges[1::2])/(2*delta),-1.15,1.15)
                inward=unit(np.array((-side,side*slope_y,side*slope_z)))
                finger=np.array((0.,-.96,-.24))
                finger-=inward*(inward@finger)
                twist=self.palm_frame(suffix,root@finger,root@inward)
            else:
                base=align(forearm[2]-forearm[1],end-middle)
                twist=rotation((1,0,0),swing)@base
            points=np.vstack((local_palm@twist.T+end,
                              end[None]+(middle-end)*np.array((.05,.20,.36))[:,None]))
            local=(points-origin)@root
            edge,distance=self.flank_edge(flank,local)
            clearance=side*(local[:,0]-edge)
            margin=np.r_[np.full(len(local_palm),.002),
                         np.asarray((.012,.017,.020))*self.height]
            valid=distance<.021
            push=np.max(np.where(valid,margin-clearance,0.),initial=0.)
            if push<.0005:
                break
            target+=root[:,0]*(side*min(push*1.08,.046))
        return middle,end,twist

    def solve(self, key, dt=0., *, phase_seconds=None):
        h=self.height
        neutral=key=='tpose'
        moving=key in GAIT_KEYS
        sprint=key.endswith('_run')
        feminine=key.startswith('female')
        if phase_seconds is None:
            self.phase_time+=dt
            phase_seconds=self.phase_time
        period=gait_period(key)
        phase=phase_seconds*(2*np.pi/period) if moving else 0.
        amplitude=h*(.010 if sprint else .0039) if moving else 0.
        bob=amplitude*(-np.cos(2*phase))
        lean=.19 if sprint else .075 if moving else 0.
        expressive_walk=key=='female_walk'
        pelvis_yaw=(.060 if feminine else .052) if sprint else .074
        sway=pelvis_yaw*np.sin(phase) if moving else 0.
        lateral_shift=.012*np.sin(phase) if moving else 0.
        roll=(.057 if feminine else .039)*np.cos(phase-.24) if moving else 0.
        if expressive_walk:
            lean=.026
            sway=.114*np.sin(phase+.13)
            # The opposite leg supports the body while this leg swings.
            # Roll drops the swing hip as the pelvis shifts over the support foot.
            roll=.112*np.cos(phase-.22)
            lateral_shift=-.021*np.cos(phase-.22)
        # Girdle motion is expressed in the same stride harmonics as the
        # tissue response. The clavicles rotate about their sternal ends.
        thorax_yaw,thorax_roll,clavicle_yaw,clavicle_roll=(0j,0j,0j,0j)
        if moving:
            if sprint:
                thorax_yaw=(.163 if feminine else .106)*np.exp(-.98j)
                thorax_roll=(.039 if feminine else .032)*np.exp(.42j)
                clavicle_yaw=(.066 if feminine else .057)*np.exp(-.25j)
                clavicle_roll=.024*np.exp(.2j)
            else:
                thorax_yaw=(.055 if feminine else .040)*np.exp(-1.48j)
                thorax_roll=(.031 if feminine else .024)*np.exp(.62j)
                clavicle_yaw=(.034 if feminine else .027)*np.exp(-.26j)
                clavicle_roll=.012*np.exp(.2j)
        stride_phase=np.exp(1j*phase)
        chest_yaw=(thorax_yaw*stride_phase).imag
        chest_roll=(thorax_roll*stride_phase).imag
        shoulder_yaw=(clavicle_yaw*stride_phase).imag
        shoulder_roll=(clavicle_roll*stride_phase).imag
        turn=rotation((0,0,1),sway)
        root=turn@rotation((0,1,0),roll)@rotation((1,0,0),lean)
        pivot=self.joints['spine'][1]
        shift=np.array((h*lateral_shift,0.,
                        bob-h*(0. if neutral else .032 if sprint else .011)))
        rotations=np.empty((len(self.names),3,3),dtype='f4')
        translations=np.empty((len(self.names),3),dtype='f4')
        targets={}
        segments={}
        palms={}
        pelvis_origin=pivot+shift-root@pivot
        for i,name in enumerate(self.names):
            parent,a,b,_=self.joints[name]
            if parent is None:
                inherited=root
                head=pivot+shift
            else:
                parent_id=self.index[parent]
                inherited=rotations[parent_id]
                head=inherited@a+translations[parent_id]
            direction=inherited@(b-a)
            prefix,_,suffix=name.partition('.')
            side=1 if suffix=='L' else -1
            cycle=phase+(np.pi if side<0 else 0.)
            if neutral:
                if prefix in ('upper_arm','forearm'):
                    direction=np.array((float(side),0.,0.))
            elif prefix=='thigh':
                knee=self.joints['shin.'+suffix]
                ankle=knee[2]
                stride=h*((.218 if feminine else .235) if sprint else (.148 if feminine else .166))
                foot_y=-stride*np.sin(cycle) if moving else 0.
                swing=max(np.cos(cycle)+(.20 if sprint else 0.),0.)**1.45 if moving else 0.
                lift=h*(.108 if sprint else .050)*swing
                track=.059 if feminine else .071
                if expressive_walk:
                    # Draw the swinging foot inward as it passes, then plant
                    # just to its own side of the body's line of travel.
                    track=.039-.010*swing
                    foot_y=-.120*h*np.sin(cycle)
                    lift=.044*h*swing
                target=np.array((side*h*track,ankle[1]+foot_y,ankle[2]+lift))
                middle,end=two_link(head,target,np.linalg.norm(b-a),np.linalg.norm(knee[2]-knee[1]),
                                    np.array((side*.12,-1.,0.)))
                direction=middle-head
                targets['shin.'+suffix]=end
            elif prefix=='shin':
                direction=targets[name]-head
            elif prefix=='foot':
                ankle_pitch=(.18 if sprint else .095)*np.sin(cycle) if moving else 0.
                if expressive_walk:
                    # Raise the toe on reaching forward and the heel on
                    # leaving the ground. The foot is level at mid-stance.
                    reach=np.sin(cycle)
                    ankle_pitch=-.165*reach*abs(reach)
                direction=rotation((1,0,0),ankle_pitch)@(b-a)
            elif prefix=='upper_arm':
                forearm=self.joints['forearm.'+suffix]
                hip=self.joints['thigh.'+suffix][1]
                if key=='hips':
                    target=pelvis_origin+root@np.array((side*.11*h,hip[1]+.002*h,hip[2]+.056*h))
                    pole=np.array((side,-.05,.24))
                else:
                    arm_swing=h*(.148 if sprint else .132)*np.sin(cycle) if moving else 0.
                    if expressive_walk:
                        arm_swing=.074*h*np.sin(cycle-.10)
                    target=np.array((side*h*(.135 if sprint else .129),-.023*h+arm_swing,
                                     head[2]-h*(.218 if sprint else .290)))
                    pole=np.array((side*.36,.84 if not sprint else 1.,.16))
                upper=np.linalg.norm(b-a)
                lower=np.linalg.norm(forearm[2]-forearm[1])
                middle,end=two_link(head,target,upper,lower,pole)
                if self.compliant_contact and (moving or key=='stand'):
                    # Keep the arm close to the body with a small resting
                    # separation. Only forward swing is shortened with load.
                    forward=max(0.,-np.sin(cycle)) if moving else 0.
                    swing=rotation((0,-side,0),self.swing_load*.085)
                    if moving:
                        swing=rotation((1,0,0),self.swing_load*(.13+.29*forward))@swing
                    middle=head+swing@(middle-head)
                    end=head+swing@(end-head)
                if moving or key=='hips':
                    wrist=(.13 if sprint else .095)*np.sin(cycle-.52) if moving else 0.
                    flank=self.posed_flank(suffix,rotations[:i],translations[:i],root,pelvis_origin)
                    middle,end,palms[suffix]=self.arm_for_flank(
                        head=head,target=end,pole=pole,upper=upper,lower=lower,suffix=suffix,
                        hips=key=='hips',root=root,origin=pelvis_origin,swing=wrist,flank=flank)
                direction=middle-head
                targets['forearm.'+suffix]=end
            elif prefix=='forearm':
                direction=targets[name]-head
            elif prefix=='toe' and moving:
                # Flex the forefoot as the heel lifts during push-off.
                push=max(np.sin(cycle-.34),0.)**2
                direction=rotation((1,0,0),(.22 if sprint else .16)*push)@direction
            transform=align(inherited@(b-a),direction)@inherited
            if prefix=='hand' and suffix in palms:
                transform=palms[suffix]
            if moving and name=='spine.002':
                transform=(rotation((0,0,1),.35*(chest_yaw-sway))
                           @rotation((0,1,0),.45*(chest_roll-roll))@transform)
            elif moving and name=='spine.003':
                transform=rotation((0,0,1),chest_yaw)@rotation((0,1,0),chest_roll)@rotation((1,0,0),lean)
            elif moving and name=='spine.004':
                transform=rotation((0,0,1),-.73*chest_yaw)@rotation((0,1,0),-.70*chest_roll)@transform
            elif moving and prefix=='shoulder':
                transform=inherited@rotation((0,0,1),shoulder_yaw)@rotation((0,1,0),shoulder_roll)
            rotations[i]=transform
            translations[i]=head-transform@a
            if name in self.radius:
                segments[name]=(head,transform@(b-a)+head)
        position=np.zeros_like(self.vertices)
        for index,(vertices,weight) in enumerate(self.influences):
            moved=self.vertices[vertices]@rotations[index].T+translations[index]
            position[vertices]+=moved*weight
        if len(self.soft):
            chest_index=self.index['spine.003']
            chest_rotation=rotations[chest_index]
            displacement=np.zeros((len(self.soft),3))
            if moving:
                # Combine the two continuous fascial footprints in chest
                # coordinates. The same boundary motion excites the free bulk.
                attachment=self.pectoral_yaw*shoulder_yaw+self.pectoral_roll*shoulder_roll
                position[self.soft]+=attachment@chest_rotation.T
                displacement=self.tissue_displacement(
                    chest_rotation,amplitude,phase,period,expressive_walk,
                    thorax_yaw,thorax_roll,clavicle_yaw,clavicle_roll)
            self.deform_soft_tissue(position,segments,displacement,moving,neutral,
                                    chest_rotation,translations[chest_index])
        if len(self.feet):
            bottom=float(position[self.feet,2].min())
            position[:,2]-=min(0.,bottom) if sprint else bottom
        return position

    def tissue_displacement(self, chest_rotation, amplitude, phase, period, expressive,
                            thorax_yaw, thorax_roll, clavicle_yaw, clavicle_roll):
        # Damped response to stride translation and to the rotational
        # acceleration of the chest wall, evaluated on a periodic cycle.
        natural=self.tissue_frequency
        frequency=2*np.pi/period
        damping=.76*natural

        def response(rate):
            return rate**2/complex(natural**2-rate**2,damping*rate)

        stride=response(frequency)*np.exp(1j*phase)
        bounce=-amplitude*(response(2*frequency)*np.exp(2j*phase)).real
        lateral_drive=(.021j*np.exp(-.22j) if expressive else .012)
        lateral=(stride*lateral_drive).imag*self.height
        yaw=(stride*thorax_yaw).imag
        roll=(stride*thorax_roll).imag
        relative=self.vertices[self.soft]-self.joints['spine.003'][1]
        gravity=(np.array((0.,0.,-9.80665))@chest_rotation-np.array((0.,0.,-9.80665)))/natural**2
        lateral_limit=self.height*.025
        local=np.column_stack((
            np.clip(lateral-yaw*relative[:,1]+roll*relative[:,2]+gravity[0],
                    -lateral_limit,lateral_limit),
            .40*bounce+yaw*relative[:,0]+gravity[1],
            1.62*bounce-roll*relative[:,0]+gravity[2]))
        # A driven spring's displacement relative to its moving base
        # has transfer function omega² / (k - omega² + i*c*omega).
        # Propagate the distributed boundary load with a non-rigid response.
        local+=self.pectoral_yaw*(stride*clavicle_yaw).imag
        local+=self.pectoral_roll*(stride*clavicle_roll).imag
        # Differential lag across the tissue induces twist and tilt.
        # A trace-free stretch model distributes strain throughout each
        # lobe, including the outer bulk, with a smooth attachment taper.
        mobility=float(local_influence(self.mass,.20,1.20))
        cyclic=(response(2*frequency)*np.exp(2j*phase)).real
        for patch in self.tissue_patches:
            members,side=patch.members,patch.side
            radial=self.vertices[self.soft[members]]-patch.centre
            twist=mobility*(.18*stride.imag+side*.095*stride.real)
            tilt=mobility*(.16*stride.real+side*.10*stride.imag)
            bend=rotation((0.,0.,1.),twist)@rotation((1.,0.,0.),tilt)
            stretch=mobility*np.clip(.14*cyclic+side*.072*stride.real,-.10,.10)
            strain=np.exp(np.array((-.34,-.66,1.))*stretch)
            local[members]+=(radial*strain)@bend.T-radial
        # The linear response is valid at low strain. Passive fascia and
        # skin stiffen as the tissue moves farther from its resting shape.
        # Scale the soft limit with the linear size of the mobile volume.
        excursion=.028*np.cbrt(max(.18,self.mass))
        motion=local*self.tissue_mobility
        strain=np.linalg.norm(motion,axis=1,keepdims=True)/excursion
        return (motion/np.sqrt(1.+strain**2))@chest_rotation.T

    def resolve_medial_contact(self, soft, rotation, translation):
        # Compress the mobile side against the medial contact plane in
        # chest coordinates. Spread the reaction through the surrounding
        # bulk and redirect a portion forward and down, leaving the root fixed.
        local=(soft-translation)@rotation
        lateral=local[:,0]*self.tissue_side
        mobile=self.bounce_weight[self.soft]
        clearance=np.minimum(.00075,abs(self.vertices[self.soft,0]))
        for side in (-1.,1.):
            members=self.tissue_side==side
            hit=members&(mobile>.25)
            if not np.any(hit):
                continue
            overlap=np.maximum(clearance[hit]-lateral[hit],0.)
            if overlap.max()<=0.:
                continue
            height=local[hit,2]
            bands=np.floor((height-height.min())/.010).astype(int)
            pressure=np.zeros(bands.max()+1)
            np.maximum.at(pressure,bands,overlap)
            pressure=gaussian_filter1d(pressure,1.4,mode='nearest')
            depth=np.interp((local[members,2]-height.min())/.010,
                            np.arange(len(pressure)),pressure)
            spread=depth*mobile[members]*self.mobile_inner[members]
            local[members,1]-=.55*spread
            local[members,2]-=.18*spread
            local[hit,0]+=side*overlap
        return local@rotation.T+translation

    def underside_limits(self, position, soft, rotation, translation):
        """Find the forward contact boundary on the skinned torso."""
        if not len(self.underside):
            return None
        wall=(position[self.wall_indices]-translation)@rotation
        points=(soft[self.underside]-translation)@rotation
        xz=(0,2)
        distance,nearest=cKDTree(wall[:,xz]).query(points[:,xz],k=4)
        normal=self.wall_normals[nearest]
        samples=wall[nearest]
        horizontal=points[:,None,xz]-samples[:,:,xz]
        plane=samples[:,:,1]-np.einsum('ijk,ijk->ij',horizontal,normal[:,:,xz])/normal[:,:,1]
        weights=1./np.maximum(distance,.001)**2
        boundary=(plane*weights).sum(axis=1)/weights.sum(axis=1)
        if len(self.wall_faces):
            close=np.flatnonzero(distance[:,0]<.016)
            # Resolve close contact against the actual posed triangles.
            # Project the ray along the forward axis and use the first
            # surface it meets. The interpolated wall covers mesh borders.
            for start in range(0,len(close),1024):
                ids=close[start:start+1024]
                candidates=self.wall_neighbours[nearest[ids]].reshape(len(ids),-1)
                a,b,c=wall[self.wall_faces[candidates]].transpose(2,0,1,3)
                u=b-a
                v=c-a
                d=points[ids,None,:]-a
                denom=u[:,:,0]*v[:,:,2]-u[:,:,2]*v[:,:,0]
                valid=(candidates>=0)&(abs(denom)>1e-10)
                denom=np.where(valid,denom,1.)
                s=(d[:,:,0]*v[:,:,2]-d[:,:,2]*v[:,:,0])/denom
                t=(u[:,:,0]*d[:,:,2]-u[:,:,2]*d[:,:,0])/denom
                inside=valid&(s>=-1e-5)&(t>=-1e-5)&(s+t<=1.00001)
                contact_y=(a[:,:,1]+s*u[:,:,1]+t*v[:,:,1])
                first=np.where(inside,contact_y,np.inf).min(axis=1)
                boundary[ids]=np.minimum(boundary[ids],first)
        # Convert normal clearance to travel along the forward axis.
        # The lower flank is oblique, so a fixed fore-aft gap is
        # insufficient there to keep adjacent triangles separated.
        normal_y=-normal[:,:,1]/np.maximum(np.linalg.norm(normal,axis=2),1e-8)
        slope=(normal_y*weights).sum(axis=1)/weights.sum(axis=1)
        clearance=.0052*self.underside_mobility/np.maximum(slope,.30)
        shoulder_transition=(1.-self.underside_mobility)**2*.034
        nearby=distance[:,0]<.016
        limits=np.full(len(position),np.inf)
        indices=self.soft[self.underside[nearby]]
        limits[indices]=(boundary-clearance+shoulder_transition)[nearby]
        return limits

    def confine_underside(self, position, soft, rotation, translation):
        limits=self.underside_limits(position,soft,rotation,translation)
        if limits is not None:
            posterior=(soft-translation)@rotation[:,1]
            excess=np.maximum(posterior-limits[self.soft],0.)
            soft-=excess[:,None]*rotation[:,1]
        return limits

    def conserve_tissue_volume(self, position, rotation, translation, limits=None):
        # Pressure acts parallel to the medial wall. The underside caps
        # the posterior correction against the posed torso.
        direction=rotation[:,1]
        size=np.cbrt(max(1.,self.mass/.90))
        maximum_travel=min(.082,.028+.027*(size**2-1.))
        for patch in self.tissue_patches:
            origin=patch.backing@rotation.T+translation
            vertices=position[patch.vertices]
            room=(limits[patch.vertices]-(vertices-translation)@direction
                  if limits is not None else np.full(len(vertices),np.inf))
            room=np.maximum(room,0.)
            a,b,c=(vertices[patch.faces]-origin).transpose(1,0,2)
            cross=np.cross(b,c)
            current=np.einsum('ij,ij->',a,cross)/6.
            # The signed volume is exactly linear in parallel vertex
            # offsets. Assemble its sensitivities once per frame.
            slopes=np.column_stack((cross@direction,np.cross(c,a)@direction,
                                    np.cross(a,b)@direction))/6.
            sensitivity=np.bincount(patch.faces.ravel(),weights=slopes.ravel(),
                                    minlength=len(vertices))
            needed=patch.volume-current
            compliance=sensitivity@patch.pressure_weight
            if abs(compliance)<=1e-8:
                continue
            amount=np.clip(needed/compliance,-maximum_travel,maximum_travel)
            travel=np.minimum(amount*patch.pressure_weight,room)
            if np.any(amount*patch.pressure_weight>room):
                # Once a vertex contacts the wall, route the remaining
                # pressure through the free surface.
                # Rear-facing triangles contribute with the opposite
                # sign. Removing their travel can increase the overall
                # response, so the bracket starts at zero pressure.
                low=0.
                high=maximum_travel
                for _ in range(18):
                    candidate=(low+high)/2
                    trial=np.minimum(candidate*patch.pressure_weight,room)
                    if (sensitivity@trial-needed)*compliance<0.:
                        low=candidate
                    else:
                        high=candidate
                travel=np.minimum((low+high)/2*patch.pressure_weight,room)
            position[patch.vertices]+=travel[:,None]*direction

    def deform_soft_tissue(self, position, segments, displacement, moving, neutral,
                           rotation, translation):
        weight=self.soft_weight[self.soft]
        soft=position[self.soft]+self.bounce_weight[self.soft,None]*displacement
        if self.compliant_contact and not neutral:
            for suffix,side in (('L',1),('R',-1)):
                local=side*self.vertices[self.soft,0]>0.
                soft[local]=self.compress_chest(soft[local],segments,side,suffix,weight[local])
            self.finish_tissue(position,soft,moving,neutral,rotation,translation)
            return

        # Limbs are kinematic. Contact moves only the compliant skin
        # adjacent to a limb, and leaves the rig and limb vertices fixed.
        freely_moving=soft.copy()
        for name,(a,b) in segments.items():
            direction=b-a
            fraction=np.clip((soft-a)@direction/(direction@direction),0.,1.)
            direction_out=soft-(a+fraction[:,None]*direction)
            distance=np.linalg.norm(direction_out,axis=1)
            radius=self.clearance_radius[name] if moving else self.radius[name]
            overlap=np.maximum(radius+.002-distance,0.)
            soft+=direction_out*(overlap/np.maximum(distance,1e-8))[:,None]
        correction=soft-freely_moving
        if moving:
            # Bound sharp local contact corrections independently of the
            # free tissue response.
            limit=.011*self.height
            correction*=np.minimum(1.,limit/np.maximum(np.linalg.norm(correction,axis=1),1e-8))[:,None]
        weight=self.soft_weight[self.soft,None]
        soft=freely_moving+correction*np.minimum(1.,2.3*weight)
        self.finish_tissue(position,soft,moving,neutral,rotation,translation)

    def finish_tissue(self, position, soft, moving, neutral, rotation, translation):
        if moving:
            soft=self.resolve_medial_contact(soft,rotation,translation)
        limits=None if neutral else self.confine_underside(position,soft,rotation,translation)
        position[self.soft]=soft
        if moving:
            self.conserve_tissue_volume(position,rotation,translation,limits)
