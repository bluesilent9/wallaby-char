"""Fuse rounded tissue volumes into the character's closed skin surface."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from skimage.measure import marching_cubes
from pathlib import Path
from anatomy_join import preserve_anatomical_detail
from chest_physics import GravityModel, tetra_basis


def inside_slices(vertices, faces, axes, cancelled):
    """Rasterise cross-sections by taking the parity of x intersections."""
    xs, ys, zs = axes
    triangles = vertices[faces]
    minimum = triangles[:, :, 2].min(axis=1)
    maximum = triangles[:, :, 2].max(axis=1)
    surface = np.zeros((len(zs),len(ys),len(xs)), dtype=bool)
    edges = np.array([[0,1],[1,2],[2,0]])
    for i,z in enumerate(zs):
        if cancelled():
            return None
        active = triangles[(minimum<=z)&(maximum>z)]
        endpoints = active[:, edges]
        first,last = endpoints.transpose(2,0,1,3)
        hit = (first[...,2] > z) != (last[...,2] > z)
        batches = hit.sum(axis=1)==2
        first,last = first[batches][hit[batches]],last[batches][hit[batches]]
        delta = last-first
        points = first[:,:2] + (z-first[:,2,None])*delta[:,:2]/delta[:,2,None]
        first,last = points.reshape(-1,2,2).transpose(1,0,2)
        dx,dy = (last-first).T
        crossings = (first[:,1] > ys[:,None]) != (last[:,1] > ys[:,None])
        row,column = np.nonzero(crossings)
        x = first[column,0] + (ys[row]-first[column,1])*dx[column]/dy[column]
        indices = np.searchsorted(xs,x)
        np.logical_xor.at(surface[i],(row[indices<len(xs)],indices[indices<len(xs)]),True)
        surface[i] = np.logical_xor.accumulate(surface[i],axis=1)
    return surface


def arm_distance_field(vertices, arm_influence, body, axes, stature, step):
    """Cast the upper arm's skinning region into the torso sampling grid."""
    xs,ys,zs=axes
    outer = xs[None,None,:] > .092*stature
    shoulder = zs[:,None,None] > .65*stature
    iz,iy,ix = np.nonzero(body & outer & shoulder)
    samples = np.column_stack((xs[ix],ys[iy],zs[iz]))
    nearest = cKDTree(vertices).query(samples,workers=1)[1]
    is_arm = arm_influence[nearest] > .52
    region = np.zeros_like(body)
    region[iz,iy,ix] = is_arm
    distance = distance_transform_edt(~region).astype('f4')
    distance -= distance_transform_edt(region).astype('f4')
    distance *= step
    return gaussian_filter(distance,1.1)


def sample_contact(field, points, origin, step):
    """Sample signed distances and the exact trilinear gradient in metres."""
    coordinates = (points-origin)/step
    bounds = np.array(field.shape[::-1])-1
    inside = ((coordinates>=0)&(coordinates<bounds)).all(axis=1)
    distances = np.full(len(points),1.)
    gradient = np.zeros_like(points)
    lower = coordinates[inside].astype(int)
    x,y,z = lower.T
    u,v,w = (coordinates[inside]-lower).T
    a,b = field[z,y,x],field[z,y,x+1]
    c,d = field[z,y+1,x],field[z,y+1,x+1]
    e,f = field[z+1,y,x],field[z+1,y,x+1]
    g,h = field[z+1,y+1,x],field[z+1,y+1,x+1]
    front = (1-u)*a+u*b
    back = (1-u)*c+u*d
    upper_front = (1-u)*e+u*f
    upper_back = (1-u)*g+u*h
    low = (1-v)*front+v*back
    high = (1-v)*upper_front+v*upper_back
    distances[inside] = (1-w)*low+w*high
    gradient[inside,0] = ((1-w)*((1-v)*(b-a)+v*(d-c)) + w*((1-v)*(f-e)+v*(h-g)))/step
    gradient[inside,1] = ((1-w)*(back-front)+w*(upper_back-upper_front))/step
    gradient[inside,2] = (high-low)/step
    return distances,gradient


def smooth_union(a, b, softness):
    t = np.maximum(softness-np.abs(a-b),0) / softness
    return np.minimum(a,b) - (.25*softness)*t*t


def join_at_attachment(torso, tissue, attachment_weight, softness):
    # The blend decays smoothly with distance from the torso. Its
    # cubic falloff has continuous curvature at the edge of support.
    gap = np.maximum(torso,0.)
    influence = np.exp(-(gap/.032)**4)
    overlap = np.maximum(1-np.abs(torso-tissue)/softness,0.)
    return np.minimum(torso,tissue) - (softness/6)*attachment_weight*influence*overlap**3


def transfer_attributes(vertices, faces, new_vertices, new_faces, weights, uv):
    distances, ids = cKDTree(vertices).query(new_vertices,k=3,workers=1)
    influence = 1/np.maximum(distances,1e-6)**2
    influence /= influence.sum(axis=1,keepdims=True)
    transferred = np.zeros((len(new_vertices),weights.shape[1]),dtype='f4')
    for j in range(ids.shape[1]):
        for start in range(0,len(new_vertices),16000):
            block = slice(start,start+16000)
            transferred[block] += influence[block,j,None]*weights[ids[block,j]]
    # Choose UVs from a source face by centroid to keep the three corners
    # on the same island at a UV seam. Skin weights are blended separately.
    _, uv_source = cKDTree(vertices[faces].mean(axis=1)).query(new_vertices[new_faces].mean(axis=1),workers=1)
    source_triangles = vertices[faces[uv_source]]
    difference = new_vertices[new_faces][:,:,None]-source_triangles[:,None]
    closest = np.einsum('...i,...i->...',difference,difference).argmin(axis=2)
    uv_out = uv[uv_source[:,None],closest]
    return transferred.astype('f4'),uv_out.astype('f4'),uv_source


def regularize_reference(points, cells, skin, nipple_nodes):
    """Round the voxel-derived material reference before applying loads."""
    def averaging_graph(faces, pairs):
        edges=np.unique(np.sort(faces[:,pairs].reshape(-1,2),axis=1),axis=0)
        row,col=np.concatenate((edges,edges[:,::-1])).T
        matrix=csr_matrix((np.ones(len(row)),(row,col)),shape=(len(points),len(points)))
        degree=np.asarray(matrix.sum(axis=1)).ravel()
        return matrix,np.maximum(degree,1)[:,None]

    surface=np.unique(skin)
    surface_graph,surface_degree=averaging_graph(skin,[[0,1],[1,2],[2,0]])
    surface_target=points.copy()
    relax=np.where(np.isin(surface,nipple_nodes),.16,.46)[:,None]
    for _ in range(6):
        mean=surface_graph@surface_target/surface_degree
        surface_target[surface]+=relax*(mean[surface]-surface_target[surface])

    adjacency,degree=averaging_graph(cells,[[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])
    moved=surface_target-points
    interior=np.ones(len(points),dtype=bool)
    interior[surface]=False
    for _ in range(14):
        mean=adjacency@moved/degree
        moved[interior]=mean[interior]
    original=np.linalg.det(tetra_basis(points,cells))
    for strength in (1.,.75,.5,.25):
        relaxed=points+strength*moved
        jacobian=np.linalg.det(tetra_basis(relaxed,cells))/original
        if np.all(jacobian>.15):
            return relaxed
    return points


def unloaded_volume(target, load, fullness, preset):
    asset = Path(__file__).resolve().parent / 'assets' / 'chest_phantom.npz'
    with np.load(asset) as data:
        neutral = data['rest'].astype(float)
        tets, skin, attachments = (data[key] for key in ('tets','skin','attachment'))
        mix, fibers = (data[key].astype(float) for key in ('tissue_mix','fibers'))
    nipple_nodes = np.unique(tets[mix[:,5]>.05])
    # Near the lower medial face, distribute adipose growth across the
    # septal network instead of carrying a concentrated strip of
    # ligament reinforcement forward from the source phantom.
    centres = neutral[tets].mean(axis=1)
    medial = .5-.5*np.tanh(5.*centres[:,0]/np.ptp(neutral[:,0]))
    lower = .5-.5*np.tanh(5.*centres[:,2]/np.ptp(neutral[:,2]))
    loosen = .45*load**2*medial*lower*mix[:,2]
    mix[:,2] -= loosen
    mix[:,0] += loosen
    neutral = regularize_reference(neutral,tets,skin,nipple_nodes)
    # Model fat-dominant adult hypertrophy. Keep the phantom's muscle,
    # epidermis, and areolar fractions and retain the spatial gland and
    # ligament pattern at reduced concentration as fatty tissue expands.
    hypertrophy = np.clip((target*1000-.85)/3.40,0.,1.)
    hypertrophy = hypertrophy**2*(3-2*hypertrophy)
    replaced = mix[:,1:3]*(.62*hypertrophy)
    mix[:,1:3] -= replaced
    mix[:,0] += replaced.sum(axis=1)
    initial_volume = np.abs(np.linalg.det(tetra_basis(neutral,tets))).sum()/6
    scale = np.cbrt(target/initial_volume)
    bias, power, retention = preset
    profile = (1-.83*load)/(1+max(0,fullness-1))
    scales = np.array([1.02+.24*load, .94+.22*(fullness-1)+.12*(power-1.35)*profile, 1.04+.18*bias*profile])
    neutral *= scales*scale
    # More filled tissue has a broader upper anterior envelope in
    # its unloaded state. This modifies material coordinates before
    # loading; the membrane and elasticity then determine equilibrium.
    high_fill=np.clip((fullness-.50)/1.30,0.,1.)
    z=neutral[:,2]/max(np.ptp(neutral[:,2]),1e-8)
    anterior=np.maximum(neutral[:,1]-np.min(neutral[:,1]),0.)
    neutral[:,1]+=anterior*(.10+.28*high_fill)*np.tanh(3.1*z)
    return neutral, tets, skin, attachments, mix, fibers, nipple_nodes



def preserve_skin_detail(field, occupied, points, faces, region, axes, step):
    """Sample the solved skin locally in 3D, including overhangs."""
    if not len(region):
        return
    centre = points[region].mean(axis=0)
    radius = max(3*step, 1.25*np.linalg.norm(np.ptp(points[region],axis=0)))
    indices = [np.flatnonzero(abs(axis-coordinate)<radius)
               for axis,coordinate in zip(axes,centre)]
    if not all(len(index) for index in indices):
        return
    xi,yi,zi = indices
    location = np.ix_(zi,yi,xi)
    z,y,x = np.meshgrid(axes[2][zi],axes[1][yi],axes[0][xi],indexing='ij')
    samples = np.column_stack((x.ravel(),y.ravel(),z.ravel()))
    distance = np.full(len(samples),np.inf)
    triangles = points[faces]
    near = np.linalg.norm(triangles-centre,axis=2).min(axis=1)<2*radius
    if not near.any():
        return
    for a,b,c in triangles[near]:
        ab,ac = b-a,c-a
        normal = np.cross(ab,ac)
        area = np.linalg.norm(normal)
        if area<1e-12:
            continue
        normal /= area
        delta = samples-a
        height = delta @ normal
        v = (np.cross(delta,ac) @ normal)/area
        w = (np.cross(ab,delta) @ normal)/area
        inside = (v>=0)&(w>=0)&(v+w<=1)
        closest = np.where(inside,height**2,np.inf)
        for start,end in ((a,b),(b,c),(c,a)):
            edge = end-start
            offset = samples-start
            fraction = np.clip((offset @ edge)/(edge @ edge),0.,1.)
            diff = offset-fraction[:,None]*edge
            closest = np.minimum(closest,np.einsum('ij,ij->i',diff,diff))
        distance = np.minimum(distance,closest)
    # Use the closed-volume interior test for the sign. The nearest
    # triangle alone is ambiguous at an edge or an overhang.
    signed = np.where(occupied[location],-1.,1.)*np.sqrt(distance.reshape(x.shape))
    if not np.isfinite(signed).all():
        return
    signed = gaussian_filter(signed,.60)
    radial = np.sum((samples-centre)**2,axis=1)/radius**2
    weight = np.maximum(1-radial,0.)**2
    field[location] += weight.reshape(x.shape)*(signed-field[location])


def rounded_chest(vertices, faces, uv, weights, stature, cup_volume_l, arm_influence, chest_joint, anchor,
                  fullness, stretch, preset, thorax, cancelled):
    """Extract skin from the torso field and the settled tissue volumes."""
    step = .0042
    lower = vertices.min(axis=0).copy()
    lower[1] = min(lower[1], -.23-.077*np.cbrt(cup_volume_l))
    axes = [np.arange(lo-3.137*step,hi+4*step,step) for lo,hi in zip(lower,vertices.max(axis=0))]
    # Include the sagittal plane as a sample, so the mesher can
    # resolve a contact crease even when it is narrower than a cell.
    across = int(np.ceil(max(abs(axes[0][0]),abs(axes[0][-1]))/step))
    axes[0] = np.arange(-across,across+1)*step
    xs,ys,zs = axes
    base = inside_slices(vertices,faces,axes,cancelled)
    if base is None:
        return None
    occupied_field = np.zeros(base.shape,dtype='f4')
    # Anti-alias the reconstructed trunk. The head, hands and feet
    # are retained from the fitted source at the final join.
    gaussian_filter(base.astype('f4'),1.23,output=occupied_field)
    # Preserve the fitted posterior median cleft while anti-aliasing the
    # broader gluteal envelope. It is narrower than the torso kernel.
    cx=np.flatnonzero(abs(xs)<.022*stature)
    cy=np.flatnonzero(ys>.041*stature)
    cz=np.flatnonzero((zs>.41*stature)&(zs<.57*stature))
    if len(cx) and len(cy) and len(cz):
        patch=np.ix_(cz,cy,cx)
        finer=gaussian_filter(base[patch].astype('f4'),.52)
        taper=np.exp(-((xs[cx]/(.010*stature))**4))[None,None,:]
        taper=taper*np.sin(np.linspace(0,np.pi,len(cz)))[:,None,None]**2
        taper=taper*np.clip((ys[cy]-.041*stature)/(.013*stature),0.,1.)[None,:,None]
        occupied_field[patch]+=taper*(finer-occupied_field[patch])
    occupied_field *= -2*step
    occupied_field += step
    chest_z = (zs>anchor[2]-.39) & (zs<anchor[2]+.18)
    broad_support = np.clip((cup_volume_l - 1.0) / 2.7, 0., 1.)
    broad_support = broad_support**2 * (3 - 2*broad_support)
    chest_y = ys<(.031+.048*broad_support)
    chest_x = abs(xs)<.32
    slices = np.s_[np.flatnonzero(chest_z)[0]:np.flatnonzero(chest_z)[-1]+1,
                   :np.flatnonzero(chest_y)[-1]+1,
                   np.flatnonzero(chest_x)[0]:np.flatnonzero(chest_x)[-1]+1]
    x = xs[chest_x][None,None,:]
    y = ys[chest_y][None,:,None]
    z = zs[chest_z][:,None,None]
    here = base[slices].copy()
    local_axes = xs[chest_x],ys[chest_y],zs[chest_z]
    arm_distance = arm_distance_field(vertices,arm_influence,here,local_axes,stature,step)
    arm_clearance = .76*step
    yz_front = np.argmax(here[:,:,x.size//2],axis=1)
    sternum = gaussian_filter1d(ys[yz_front],2.)
    # Remove the old anatomical bulge before adding any new tissue.
    # The cut dies off at the sternum, armpits and the vertical endpoints.
    h = stature
    wall_z = anchor[2] - h*.017
    wall_offset,_ = thorax.anterior_offset(x)
    wall = sternum[:,None,None] + wall_offset
    # A larger tissue footprint loads more of the chest wall. Use a
    # progressively wider, gentler transition into the lean torso.
    support_power = 6 - 2*broad_support
    support_width = h*(.058 + .015*broad_support)
    blend = (np.exp(-(abs(z-wall_z)/(h*.087))**support_power)
             * np.exp(-(abs(abs(x)-h*.053)/support_width)**support_power))
    chest_wall = y-wall
    target = cup_volume_l*.001
    softness = .038 + .019*np.clip((cup_volume_l-.5)/3,0,1)
    load = np.clip((cup_volume_l-.52)/4.3,0,1)
    # Attach to the same rib-cage field that defines the torso contact.
    apex_x = h*.043 + .039*load
    apex_x -= h*.012*broad_support
    apex_z = wall_z - h*.017*load
    front_centre = sternum[np.argmin(abs(z.ravel()-apex_z))] + h*(.028+.019*load)
    wall_slope = np.diff(sternum)/step
    # The lower face of a hanging volume can touch the torso without
    # being part of the anatomical attachment. Keep that contact fold
    # out of the blending band, using a smooth vertical transition.
    lower_attachment = apex_z - h*(.044-.038*load)
    root_transition = np.clip((z-lower_attachment)/(h*.023),0.,1.)
    root_transition = root_transition**2*(3-2*root_transition)
    attachment_weight = root_transition.copy()
    # Below the root the wall is a unilateral obstacle. Reserve a thin
    # space in the reconstruction field so marching cubes can retain
    # both sides of the contact fold, even when they are almost touching.
    fold_clearance = .0025
    # Neither side of the fold may share an extraction cell with the
    # other surface. Across a cell the two samples can be one full voxel
    # diagonal apart, even when a centreline section shows a gap.
    sampled_clearance = fold_clearance + np.sqrt(3.)*step
    # Blending should terminate before the medial contact crease as
    # well as above the unsupported lower surface.
    medial_weight = np.clip((abs(x)-step)/(h*.021),0.,1.)
    medial_weight = medial_weight**2*(3-2*medial_weight)
    # A broad attachment can transfer load through skin across the
    # sternum. The torso-distance falloff leaves the free tissue split.
    attachment_weight = attachment_weight*(medial_weight+broad_support*(1-medial_weight))
    # Smooth offsets are only valid near a torso attachment. At the
    # arm use the unblended body field and retain a small air gap.
    outside_arm = np.clip((arm_distance-arm_clearance)/softness,0.,1.)
    outside_arm = outside_arm**2*(3-2*outside_arm)
    outside_arm = np.minimum(outside_arm,outside_arm[:,:,::-1])
    attachment_weight = attachment_weight * outside_arm

    def contact(points, forward_offset):
        x_local, _, z_local = points.T
        offset,profile_dx = thorax.anterior_offset(x_local+apex_x)
        profile_y = np.interp(z_local+apex_z,z.ravel(),sternum)+offset
        bins = np.searchsorted(z.ravel(),z_local+apex_z,side="right")-1
        valid = (bins>=0)&(bins<len(wall_slope))
        profile_dz = np.where(valid,wall_slope[np.clip(bins,0,len(wall_slope)-1)],0.)
        normal = np.column_stack((-profile_dx,-np.ones_like(x_local),-profile_dz))
        return front_centre-profile_y+forward_offset,normal

    arm_origin = np.array([axis[0] for axis in local_axes])
    world_offset = np.array([apex_x,front_centre,apex_z])
    axes_to_world = np.array([1.,-1.,1.])

    def upper_arm_contact(points):
        world_points = world_offset + points*axes_to_world
        distance,normal = sample_contact(arm_distance,world_points,arm_origin,step)
        return distance,normal*axes_to_world

    distance = distance_transform_edt(~here).astype('f4')
    distance -= distance_transform_edt(here).astype('f4')
    distance *= step
    distance = gaussian_filter(distance,1.65)
    neutral_cut = -chest_wall - (1-blend)*.43
    before = -smooth_union(-distance,-neutral_cut,.021)
    before = distance + (before-distance)*outside_arm
    neutral_volume = np.clip(.5-before/step,0,1).sum()*step**3 / 2
    wall_obstacle = sampled_clearance-before-.065*root_transition

    def lateral_contact(points):
        world_points = world_offset+points*axes_to_world
        lateral = np.clip((world_points[:,0]/h-.065)/.034,0.,1.)
        lateral = lateral**2*(3-2*lateral)
        low = np.clip(((apex_z-world_points[:,2])/h-.025)/.048,0.,1.)
        low = low**2*(3-2*low)
        share = broad_support*(lateral+(1-lateral)*low)
        distance,normal = sample_contact(before,world_points,arm_origin,step)
        return share,distance,normal*axes_to_world

    def tissue_field(points, triangles, attachment, preserve_detail=False):
        placed = points-attachment
        placed[:,0] += apex_x
        placed[:,1] = front_centre - placed[:,1]
        placed[:,2] += apex_z
        side = inside_slices(placed,triangles,local_axes,cancelled)
        if side is None:
            raise InterruptedError
        if not side.any():
            raise ValueError('The chest volume lies outside the mesh domain.')
        layer = distance_transform_edt(~side).astype('f4')
        layer -= distance_transform_edt(side).astype('f4')
        layer *= step
        # Filter the sampling steps in one tissue volume before
        # reflecting it. Filtering both together welds the midline.
        layer = gaussian_filter(layer,1.65+2.9*load)
        if preserve_detail:
            preserve_skin_detail(layer,side,placed,triangles,nipple_nodes,local_axes,step)
        # The two symmetric surfaces meet at the midline. Keep a
        # sub-voxel clearance so reconstruction retains the crease.
        layer = -smooth_union(-layer,arm_distance-arm_clearance,step)
        layer = np.maximum(layer,(.35-.19*broad_support)*step-x)
        layer = np.minimum(layer,layer[:,:,::-1])
        layer = np.maximum(layer,wall_obstacle)
        joined=join_at_attachment(before,layer,attachment_weight,softness)
        return (joined,layer) if preserve_detail else joined

    rest,tets,triangles,attachments,mix,fibers,nipple_nodes = unloaded_volume(target,load,fullness,preset)
    rest -= rest[attachments].mean(axis=0)
    minimum = rest[:,1].min()
    span = np.ptp(rest[:,1])
    posterior_fraction = np.clip((rest[:,1]-minimum)/span,0.,1.)
    back = 1-posterior_fraction
    width = np.ptp(rest[:,0])
    height = np.ptp(rest[:,2])
    root_x = rest[:,0]/(width*(.42-.08*broad_support))
    root_z = (rest[:,2]-.035*height*broad_support)/(height*(.42-.06*broad_support))
    attachment_radius = np.hypot(root_x,root_z)
    attachment_core = np.exp(-attachment_radius**4)
    fascia_depth = .22-.06*broad_support
    fascia = 20*attachment_core*np.exp(-(posterior_fraction/fascia_depth)**2)
    fixed = attachments[(attachment_radius[attachments]<(.63-.01*broad_support))
                        & (posterior_fraction[attachments]<.055)]
    if len(fixed)<3:
        fixed = attachments[np.argsort(attachment_radius[attachments]+posterior_fraction[attachments])[:6]]

    # Build a rounded posterior shell in material coordinates. Interpolate
    # from this shell to the original anterior surface through each depth
    # column. The cap remains below the front of the column, preserving
    # its thickness and the interior tissue labels.
    radial = np.hypot(rest[:,0]/(.39*width),rest[:,2]/(.39*height))
    rear_cap = .65*(-np.expm1(-1.15*radial**2))*back
    support_centre,_ = contact(np.zeros((1,3)),0.)

    def fitted_free_shell(multiplier):
        fitted = rest*multiplier
        wall,_ = contact(fitted,0.)
        root = wall-.014-minimum*multiplier
        regular_fit = np.clip(root,-.065,.052)*back**2

        # Register the cap to the front of the rib cage. Only the small
        # pectoral footprint inherits the local rib curvature; the free
        # surface has its own curvature and can move against the torso.
        centre_offset = support_centre[0]-.009-minimum*multiplier
        local_fit = (wall-support_centre[0])*attachment_core*back**2
        rounded_fit = centre_offset+local_fit+rear_cap*span*multiplier
        fitted[:,1] += regular_fit*(1-broad_support)+rounded_fit*broad_support
        return fitted

    def fitted_pectoral_rest(multiplier):
        fitted = rest*multiplier
        # Fit the deep pectoral footprint against the curved rib cage.
        # Blend through the thickness to avoid a rectangular clamp at
        # the posterior slice of the source phantom.
        back = 1-posterior_fraction
        # The fatty envelope expands around the body of the volume. Its
        # lateral width at the fascia stays closer to the rib footprint.
        lateral = np.maximum(fitted[:,0],0.)
        fitted[:,0] -= .46*broad_support*lateral*back**2
        wall,_=contact(fitted,0.)
        root = wall - .014 - minimum*multiplier
        bounded_root = np.clip(root,-.065,.052)
        compliant_root = .085*np.tanh(root/.085)
        root = bounded_root + broad_support*(compliant_root-bounded_root)
        # Concentrate pectoral attachment around the footprint. On the
        # unsupported flank, continue the material around the outer edge
        # of the phantom's posterior truncation in its unloaded state.
        # The falloff is radial so it has no vertical or lateral cut line.
        extent = np.hypot(fitted[:,0]/(.082*h),fitted[:,2]/(.108*h))
        unsupported = np.clip((extent-.53)/1.20,0.,1.)
        unsupported = unsupported**2*(3-2*unsupported)
        attach = 1-broad_support*unsupported
        cap = .60*span*multiplier*broad_support*unsupported
        fitted[:,1] += (root*attach+cap)*back**2
        return fitted

    def fitted_reference(multiplier):
        pectoral=fitted_pectoral_rest(multiplier)
        rounded=fitted_free_shell(multiplier)
        # The muscular envelope at the upper root connects to the torso
        # across a broad band. Let the independent curved geometry take
        # over below that band and through the free rear flank.
        z = rest[:,2]/height
        free = np.clip((.24-z)/.43,0.,1.)
        free = free*free*(3-2*free)
        fitted = pectoral+(rounded-pectoral)*free[:,None]
        # Register the unloaded lower envelope close to the anterior
        # abdominal wall. A shear through the depth leaves the front
        # envelope relatively free, while collision supports the rear.
        dependent = np.clip((.03-z)/.37,0.,1.)
        dependent = dependent**2*(3-2*dependent)
        footprint = np.exp(-((fitted[:,0]+apex_x-.064*h)/(.077*h))**4)
        fitted[:,1] -= h*.039*broad_support*dependent*footprint*back**.7
        # Hypertrophic tissue expands toward the sternum below the
        # attachment. Taper the growth through the material so the
        # medial skin can round into contact under load.
        medial = .5-.5*np.tanh(5.*rest[:,0]/width)
        below_root = np.clip((.29-z)/.53,0.,1.)
        below_root = below_root**2*(3-2*below_root)
        fitted[:,0] -= h*.021*broad_support*medial*below_root*(1-.65*back**2)

        # Carry the upper lateral attachment along the chest wall with a
        # distributed shear. The free lower envelope is outside this band.
        upper = np.clip((z+.12)/.48,0.,1.)
        upper = upper**2*(3-2*upper)
        lateral = np.exp(-((fitted[:,0]+apex_x-.097*h)/(.050*h))**2)
        fitted[:,1] -= .016*h*broad_support*upper*lateral*back**2
        return fitted

    low,high = .40,1.77
    try:
        # Fit the unloaded anatomical input to the volume convention.
        # Only the equilibrium solver deforms the tissue after this fit.
        for _ in range(8):
            multiplier = (low+high)/2
            changed = tissue_field(fitted_reference(multiplier),triangles,np.zeros(3))
            added = np.clip(.5-changed/step,0,1).sum()*step**3/2-neutral_volume
            if added<target:
                low=multiplier
            else:
                high=multiplier
        rest = fitted_reference((low+high)/2)
        fiber_scale = np.linalg.norm(fibers,axis=1,keepdims=True)
        surface_tension=None
        attachment_skin=None
        dependent_contact=None
        if broad_support:
            skin_centres=rest[triangles].mean(axis=1)
            _,wall_gap,_=lateral_contact(skin_centres)
            outside=np.clip(wall_gap/.032,0.,1.)
            posterior=(1-posterior_fraction[triangles].mean(axis=1))**2
            # Distribute membrane tension over the free posterior skin.
            # The rib cage and arms supply their own normal forces.
            medial_skin = np.exp(-((skin_centres[:,0]+apex_x-.021)/(.036*h))**2)
            surface_tension = broad_support*(12.*outside**2*posterior
                                             + 9.*medial_skin*(1-posterior))
            world_rest=world_offset+rest*axes_to_world
            _,gap,_=lateral_contact(rest)
            support=np.clip((lower_attachment-world_rest[:,2])/(.033*h),0.,1.)
            dependent_contact=broad_support*support**2*(3-2*support)
            # Anchor the superficial fascia elastically where it runs
            # into the lateral chest wall. Keep the lower fold and the
            # free posterior tissue outside this narrow footprint.
            lateral=(world_rest[:,0]/h-.089)/.030
            vertical=((world_rest[:,2]-apex_z)/h-.018)/.061
            near_wall=(gap-.004)/.030
            attachment_skin=(broad_support*back**2
                             *np.exp(-lateral**4-vertical**4-near_wall**2))
        model = GravityModel(rest,tets,mix[:,1]>.5,triangles,fixed,stretch,mix,
                             fibers/np.maximum(fiber_scale,1e-12),
                             torso_wall=lambda points:contact(points,0.),
                             medial_limit=-apex_x,fascia=fascia,
                             medial_stiffness=150.+850.*broad_support,
                             arm_contact=upper_arm_contact,
                             lateral_contact=lateral_contact if broad_support else None,
                             surface_tension=surface_tension,attachment_skin=attachment_skin,
                             dependent_contact=dependent_contact,dependent_clearance=fold_clearance)
        model.skin_stiffness *= (.65+.85*fullness)/preset[2]
        model.slack_length *= 1-.062*(fullness-.5)
        model.shear *= .52+.68*fullness**1.6
        settled,measurement = model.solve(cancelled,final_iterations=round(420+600*broad_support))
        if (measurement["force_rms_n"] > .02
                or abs(measurement["settled_ml"]/measurement["reference_ml"]-1) > .04):
            raise ValueError('The chest equilibrium could not be resolved for this configuration.')
        changed,tissue = tissue_field(settled,triangles,np.zeros(3),preserve_detail=True)
    except InterruptedError:
        return None
    falloff = np.ones(here.shape,dtype='f4')
    for dim in range(3):
        steps = np.arange(here.shape[dim])
        sides = np.minimum(steps,steps[::-1])
        if dim==1:
            sides=steps[::-1]  # The front is exterior air.
        weight = np.clip(sides/5,0,1)
        weight=weight*weight*(3-2*weight)
        extent=[1,1,1]
        extent[dim]=-1
        falloff *= weight.reshape(extent)
    # The contact grid also includes the low posterior torso. Keep the
    # fitted glute skin there instead of replacing its cleft with the
    # coarser chest contact field.
    posterior=np.clip((y-.012)/.035,0.,1.)
    low=np.clip((.62*h-z)/(.075*h),0.,1.)
    guard=posterior**2*(3.-2.*posterior)*low**2*(3.-2.*low)
    falloff*=1.-guard
    occupied_field[slices] *= 1-falloff
    occupied_field[slices] += np.clip(changed,-step,step)*falloff
    if cancelled():
        return None
    points,tris,_,_=marching_cubes(occupied_field,0.,allow_degenerate=False,gradient_direction='ascent')
    points = np.column_stack([np.interp(coordinate,np.arange(len(axis)),axis)
                              for coordinate,axis in zip(points[:,::-1].T,axes)])
    points,tris=preserve_anatomical_detail(points,tris,vertices,faces,stature)
    mapped_weights,mapped_uv,source_faces=transfer_attributes(vertices,faces,points,tris,weights,uv)
    # The nearest old skin at contact can belong to the moving arm.
    # Bind the reconstructed tissue using the fields that produced it.
    body_distance,body_normal=sample_contact(before,points,arm_origin,step)
    tissue_distance,_=sample_contact(tissue,points,arm_origin,step)
    share=np.clip((body_distance-tissue_distance)/(1.25*step),0.,1.)
    share=share**2*(3-2*share)
    mapped_weights*=(1-share[:,None]).astype('f4')
    mapped_weights[:,chest_joint]+=share.astype('f4')
    underside=np.clip((lower_attachment+.009-points[:,2])/.018,0.,1.)
    underside=underside**2*(3-2*underside)
    front_wall=(abs(body_distance)<step)&(tissue_distance>body_distance)&(body_normal[:,1]<-.30)
    front_wall &= (points[:,2]<lower_attachment+.025)&(points[:,0]>x.min()+step)&(points[:,0]<x.max()-step)
    wall_indices=np.flatnonzero(front_wall)
    contact=(underside.astype('f4'),share.astype('f4'),wall_indices,
             body_normal[wall_indices].astype('f4'),body_distance.astype('f4'))
    return points.astype('f4'),tris.astype('i4'),mapped_uv,mapped_weights,contact,source_faces
