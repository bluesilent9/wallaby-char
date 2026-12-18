"""Nonlinear gravitational equilibrium for segmented tissue, in SI units."""

import numpy as np
from scipy.optimize import minimize

G = 9.80665
TISSUES = ("adipose", "glandular", "ligament", "muscle", "skin", "nipple", "TDLU", "duct", "artery", "vein")
LABELS = (1, 29, 88, 40, 2, 33, 95, 125, 150, 225)


def tetra_basis(points, cells):
    corners = points[cells]
    return (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)


def cofactor(matrix):
    a, b, c = matrix.transpose(2, 0, 1)
    return np.stack((np.cross(b, c), np.cross(c, a), np.cross(a, b)), axis=2)


def triangle_edges(triangles):
    pairs = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    return np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True)


class GravityModel:
    def __init__(self, rest, cells, glandular, skin, attachment, stretch, tissue_mix=None, fiber_axes=None, torso_wall=None, medial_limit=None, fascia=None, arm_contact=None, lateral_contact=None, surface_tension=None, attachment_skin=None, dependent_contact=None, medial_stiffness=None, dependent_clearance=.001):
        self.rest = rest
        self.cells = cells
        self.inverse_basis = np.linalg.inv(tetra_basis(rest, cells))
        self.volumes = np.abs(1 / np.linalg.det(self.inverse_basis)) / 6
        self.shear = np.where(glandular, 850., 300.)
        density = np.where(glandular, 1041., 911.)
        if tissue_mix is not None:
            # Coarse elements retain contributions from thin structures
            # even when those structures occupy a minority of the cell.
            self.shear = tissue_mix @ np.array([300., 850., 1100., 3900., 2400., 1300., 850., 750., 320., 320.])
            density = tissue_mix @ np.array([911., 1041., 1100., 1050., 1100., 1050., 1041., 1041., 1050., 1050.])
        self.fiber_axes = fiber_axes
        self.fiber_weights = tissue_mix[:, 2] * 25000. if fiber_axes is not None else None
        self.bulk = 38000.
        self.free = ~np.isin(np.arange(len(rest)), attachment)
        self.mass = np.bincount(
            cells.ravel(),
            weights=np.repeat(self.volumes * density / 4, 4),
            minlength=len(rest),
        )
        shape_gradient = np.concatenate((-self.inverse_basis.sum(axis=1, keepdims=True), self.inverse_basis), axis=1)
        self.diagonal = self.scatter(cells, (self.volumes * (self.bulk + 2*self.shear))[:, None, None] * shape_gradient**2)
        self.skin = skin
        self.surface_tension = surface_tension
        self.edges, triangle_edge_ids = triangle_edges(skin)
        self.edge_length = self.lengths(rest)
        tri = rest[skin]
        areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
        edge_area = np.bincount(triangle_edge_ids, weights=np.tile(areas / 3, 3))
        # Tension-only membrane. Increasing stretch changes its unloaded
        # material lengths. Shared nodes couple the membrane with the tissue.
        free_count = self.free[self.edges].sum(axis=1)
        self.slack_length = self.edge_length * (1 + (stretch - 1) * .12 * free_count / 2)
        self.skin_stiffness = 22. * edge_area / self.edge_length**2

        x, y, z = rest[attachment].T
        self.wall_shape = np.linalg.lstsq(self.wall_basis(x, z), y, rcond=None)[0]
        self.torso_wall = torso_wall
        self.surface_free = np.intersect1d(np.unique(skin), np.flatnonzero(self.free))
        # Preserve a thin rest clearance near the attachment on the
        # curved surrogate wall, accounting for wall-fit error.
        rest_skin = rest[self.surface_free]
        wall, _ = self.wall(rest_skin)
        self.clearance = np.clip(wall - rest_skin[:, 1], 0, None) + .00005
        # The anatomical phantom includes muscle in the domain.
        # Free torso contact needs a separate whole-body boundary.
        self.contact_stiffness = 150. if torso_wall is not None else 0.
        self.medial_limit = medial_limit
        self.medial_stiffness = self.contact_stiffness if medial_stiffness is None else medial_stiffness
        self.fascia = fascia
        self.lateral_contact = lateral_contact
        self.attachment_skin = attachment_skin
        if lateral_contact is not None:
            self.lateral_share,rest_distance,_ = lateral_contact(rest_skin)
            self.lateral_clearance = np.maximum(-rest_distance,0.)+.00005
            self.lateral_stiffness = self.contact_stiffness*self.lateral_share
            if dependent_contact is not None:
                support = dependent_contact[self.surface_free]
                # The lower tissue rests on the abdomen. Reserve rest
                # overlap allowances for the deep anatomical attachment.
                self.lateral_clearance = self.lateral_clearance*(1-support)-dependent_clearance*support
                self.lateral_stiffness += 850.*support
            if attachment_skin is not None:
                self.skin_attachment_weight = attachment_skin[self.surface_free]
                self.lateral_clearance += .008*self.skin_attachment_weight
        self.arm_contact = arm_contact
        self.arm_contact_distance = .003
        self.arm_contact_stiffness = 500.
        diagonal = self.diagonal[self.free]
        self.scale = .025 * np.sqrt(np.median(diagonal) / np.maximum(diagonal, 1e-6))

    @staticmethod
    def wall_basis(x, z):
        return np.column_stack((np.ones_like(x), x, z, x*x, x*z, z*z))

    def wall(self, points):
        if self.torso_wall is not None:
            return self.torso_wall(points)
        x, _, z = points.T
        a, b, c, d, e, f = self.wall_shape
        normal = np.column_stack((b+2*d*x+e*z, -np.ones_like(x), c+e*x+2*f*z))
        return self.wall_basis(x, z) @ self.wall_shape, normal

    def lengths(self, points):
        return np.linalg.norm(points[self.edges[:, 1]] - points[self.edges[:, 0]], axis=1)

    def scatter(self, ids, vectors):
        return np.column_stack([
            np.bincount(ids.ravel(), weights=component.ravel(), minlength=len(self.rest))
            for component in np.moveaxis(vectors, -1, 0)
        ])

    def evaluate(self, flat, gravity):
        points = self.rest.copy()
        points[self.free] = flat.reshape(-1, 3)
        deformation = tetra_basis(points, self.cells) @ self.inverse_basis
        cofactors = cofactor(deformation)
        jacobian = np.sum(deformation[:, :, 0] * cofactors[:, :, 0], axis=1)
        # A differentiable continuation keeps the line search finite even
        # if it tries a step that would invert a tetrahedron.
        cutoff = .2
        clipped = np.maximum(jacobian, cutoff)
        extension = (jacobian - clipped) / cutoff
        log_j = np.log(clipped) + extension - .5 * extension**2
        log_derivative = (1 - extension) / clipped
        squared_norm = np.sum(deformation**2, axis=(1, 2))
        strain = .5 * self.shear * (squared_norm - 3 - 2 * log_j) + .5 * self.bulk * log_j**2
        stress = self.shear[:, None, None] * deformation
        stress += ((self.bulk * log_j - self.shear) * log_derivative)[:, None, None] * cofactors
        if self.fiber_axes is not None:
            # Two in-plane directions approximate the fibrous septa.
            # They resist stretch but buckle freely in compression.
            deformed_axes = deformation @ self.fiber_axes
            excess = np.maximum(np.sum(deformed_axes**2, axis=1) - 1, 0.)
            strain += .125 * self.fiber_weights * np.sum(excess**2, axis=1)
            fiber_stress = (deformed_axes * excess[:, None, :]) @ self.fiber_axes.transpose(0, 2, 1)
            stress += .5 * self.fiber_weights[:, None, None] * fiber_stress
        nodal = ((stress @ self.inverse_basis.transpose(0, 2, 1)) * self.volumes[:, None, None]).transpose(0, 2, 1)
        gradient = self.scatter(self.cells, np.concatenate((-nodal.sum(axis=1, keepdims=True), nodal), axis=1))
        gradient[:, 2] += self.mass * gravity
        gravity_energy = np.dot(self.mass, points[:, 2] - self.rest[:, 2]) * gravity

        vectors = points[self.edges[:, 1]] - points[self.edges[:, 0]]
        lengths = np.linalg.norm(vectors, axis=1)
        tension = np.maximum(lengths - self.slack_length, 0.)
        edge_force = (self.skin_stiffness * tension / np.maximum(lengths, 1e-12))[:, None] * vectors
        gradient += self.scatter(self.edges, np.stack((-edge_force, edge_force), axis=1))

        skin = points[self.surface_free]
        wall, contact_gradient = self.wall(skin)
        penetration = np.maximum(wall - skin[:, 1] - self.clearance, 0.)
        restoring = self.contact_stiffness*penetration
        energy = np.dot(self.volumes, strain) + gravity_energy
        energy += .5*np.dot(self.skin_stiffness,tension**2)
        if self.surface_tension is not None:
            a,b,c=points[self.skin].transpose(1,0,2)
            normal=np.cross(b-a,c-a)
            doubled_area=np.linalg.norm(normal,axis=1)
            scale=.5*self.surface_tension
            traction=(scale/np.maximum(doubled_area,1e-12))[:,None]*normal
            surface_force=np.stack((np.cross(b-c,traction), np.cross(c-a,traction),
                                    np.cross(a-b,traction)),axis=1)
            gradient+=self.scatter(self.skin,surface_force)
            energy+=np.dot(scale,doubled_area)
        if self.lateral_contact is not None:
            _,distance,normal = self.lateral_contact(skin)
            lateral = np.maximum(-distance-self.lateral_clearance,0.)
            lateral_force = self.lateral_stiffness*lateral
            gradient[self.surface_free] -= lateral_force[:,None]*normal
            energy += .5*np.dot(lateral_force,lateral)
            restoring *= 1-self.lateral_share
            if self.attachment_skin is not None:
                # The superficial fascia bridges the root into the chest
                # wall. Outside its footprint the skin remains in contact only.
                extension = np.maximum(distance+.008*self.skin_attachment_weight,0.)
                stiffness = 215.*self.skin_attachment_weight
                gradient[self.surface_free] += (stiffness*extension)[:,None]*normal
                energy += .5*np.dot(stiffness,extension**2)
        gradient[self.surface_free] += restoring[:,None]*contact_gradient
        energy += .5*np.dot(restoring,penetration)
        if self.medial_limit is not None:
            medial_contact = np.maximum(self.medial_limit - skin[:,0],0.)
            gradient[self.surface_free,0] -= self.medial_stiffness * medial_contact
            energy += .5 * self.medial_stiffness * np.dot(medial_contact,medial_contact)
        if self.arm_contact is not None:
            distance,normal = self.arm_contact(skin)
            approach = np.maximum(self.arm_contact_distance-distance,0.)
            force = self.arm_contact_stiffness*approach
            gradient[self.surface_free] -= force[:,None]*normal
            energy += .5*np.dot(force,approach)
        if self.fascia is not None:
            pulled = points-self.rest
            spring_force = self.fascia[:,None]*pulled
            gradient += spring_force
            energy += .5*np.einsum('ij,ij->',spring_force,pulled)
        return energy, gradient[self.free].ravel()

    def solve(self, cancelled=lambda:False, *, final_iterations=420):
        flat = self.rest[self.free].ravel()
        trial = flat + np.random.default_rng(42).normal(0, 1e-6, flat.size)
        direction = np.random.default_rng(20).normal(size=flat.size)
        direction /= np.linalg.norm(direction)
        epsilon = 1e-7
        numeric = (self.evaluate(trial + epsilon*direction, G)[0] - self.evaluate(trial - epsilon*direction, G)[0]) / (2*epsilon)
        analytic = self.evaluate(trial, G)[1] @ direction
        if not np.isclose(numeric, analytic, atol=1e-8, rtol=1e-5):
            raise RuntimeError(f"Energy gradient disagrees with finite differences ({analytic} vs {numeric})")
        scale = self.scale.ravel()
        origin = flat.copy()
        for load in (.5, 1.):
            if self.arm_contact is not None:
                self.arm_contact_stiffness = 500. if load<1. else 1250.
            def scaled_evaluation(displacement):
                if cancelled():
                    raise InterruptedError
                energy, gradient = self.evaluate(origin + displacement*scale, G*load)
                return energy, gradient*scale

            result = minimize(
                scaled_evaluation, (flat-origin)/scale, jac=True, method="L-BFGS-B",
                options={"maxiter": final_iterations if load==1. else 420, "ftol": 1e-10, "gtol": 1e-7, "maxcor": 12},
            )
            flat = origin + result.x*scale
            if load==1. and final_iterations>420:
                residual = np.sqrt(np.mean((result.jac/scale)**2))
                if residual>.018:
                    # Restart with fresh curvature estimates after the
                    # active contact set has settled.
                    result = minimize(
                        scaled_evaluation, result.x, jac=True, method="L-BFGS-B",
                        options={"maxiter": 720, "ftol": 1e-11, "gtol": 1e-7, "maxcor": 16},
                    )
                    flat = origin + result.x*scale
        points = self.rest.copy()
        points[self.free] = flat.reshape(-1, 3)
        jacobian = np.linalg.det(tetra_basis(points, self.cells) @ self.inverse_basis)
        if not np.isfinite(points).all() or jacobian.min() <= 0:
            raise RuntimeError("Equilibrium contains inverted or invalid elements")
        wall, _ = self.wall(points[self.surface_free])
        penetration = np.maximum(wall - points[self.surface_free, 1] - self.clearance, 0.)
        return points, {
            "converged": bool(result.success),
            "termination": result.message,
            "force_rms_n": float(np.sqrt(np.mean((result.jac / scale)**2))),
            "reference_ml": float(self.volumes.sum() * 1e6),
            "settled_ml": float((jacobian @ self.volumes) * 1e6),
            "min_element_volume_ratio": float(jacobian.min()),
            "centre_of_mass_drop_mm": float(1000 * (self.mass @ (self.rest[:, 2] - points[:, 2])) / self.mass.sum()),
            "lowest_skin_drop_mm": float(1000 * (self.rest[self.skin, 2].min() - points[self.skin, 2].min())),
            "max_wall_penetration_mm": float(1000 * penetration.max()) if self.contact_stiffness else None,
            "wall_contact_nodes": int((penetration > 1e-7).sum()) if self.contact_stiffness else None,
            "mean_skin_edge_strain_percent": float(100 * np.mean(self.lengths(points) / self.edge_length - 1)),
        }

