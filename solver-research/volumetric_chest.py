"""Standalone nonlinear gravity benchmark on the EWS tissue mesh, in SI units."""

import argparse
import json
from pathlib import Path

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
    def __init__(self, rest, cells, glandular, skin, attachment, stretch, tissue_mix=None, fiber_axes=None):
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
        self.surface_free = np.intersect1d(np.unique(skin), np.flatnonzero(self.free))
        # Preserve a thin rest clearance near the attachment on the
        # curved surrogate wall, accounting for wall-fit error.
        rest_skin = rest[self.surface_free]
        wall, _ = self.wall(rest_skin)
        self.clearance = np.clip(wall - rest_skin[:, 1], 0, None) + .00005
        # The anatomical phantom includes muscle in the domain.
        # Free torso contact needs a separate whole-body boundary.
        self.contact_stiffness = 150. if tissue_mix is None else 0.
        diagonal = self.diagonal[self.free]
        self.scale = .025 * np.sqrt(np.median(diagonal) / np.maximum(diagonal, 1e-6))

    @staticmethod
    def wall_basis(x, z):
        return np.column_stack((np.ones_like(x), x, z, x*x, x*z, z*z))

    def wall(self, points):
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
        gradient[self.surface_free] += (self.contact_stiffness * penetration)[:, None] * contact_gradient
        energy = np.dot(self.volumes, strain) + gravity_energy
        energy += .5 * np.dot(self.skin_stiffness, tension**2)
        energy += .5 * self.contact_stiffness * np.dot(penetration, penetration)
        return energy, gradient[self.free].ravel()

    def solve(self):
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
            def scaled_evaluation(displacement):
                energy, gradient = self.evaluate(origin + displacement*scale, G*load)
                return energy, gradient*scale

            result = minimize(
                scaled_evaluation, (flat-origin)/scale, jac=True, method="L-BFGS-B",
                options={"maxiter": 420, "ftol": 1e-10, "gtol": 1e-7, "maxcor": 12},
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


def ews_mesh():
    from ews_fem_pipeline.prepare_simulation import generate_mesh
    from ews_fem_pipeline.prepare_simulation.simulation_settings import Settings

    settings = Settings()
    settings.model.mesh.order = 1
    settings.material.tumor.tumorous = False
    mesh = generate_mesh(settings)
    parts = mesh.tissue_parts
    rest = mesh.nodes.coords
    adipose = np.searchsorted(mesh.nodes.tags, parts.adipose.nodes)
    glands = np.searchsorted(mesh.nodes.tags, parts.glandular.nodes)
    cells = np.vstack((adipose, glands))
    used = np.unique(cells)
    skin = np.searchsorted(used, np.searchsorted(mesh.nodes.tags, parts.skin.nodes))
    attachment = np.searchsorted(used, np.searchsorted(mesh.nodes.tags, np.unique(parts.chest.nodes)))
    return rest[used], np.searchsorted(used, cells), np.arange(len(cells)) >= len(adipose), skin, attachment


def phantom_mesh(path):
    from scipy.ndimage import label

    with np.load(path) as data:
        labels = data["labels"]
        spacing = data["spacing_mm"]
    step = 13
    shape = np.array(labels.shape) // step
    nz, ny, nx = shape
    blocks = labels[:nz*step, :ny*step, :nx*step]
    blocks = blocks.reshape(nz, step, ny, step, nx, step).transpose(0, 2, 4, 1, 3, 5)
    counts = np.stack([(blocks == tissue).sum(axis=(3, 4, 5)) for tissue in LABELS], axis=-1)
    total = counts.sum(axis=-1)
    components, _ = label(total >= .5 * step**3)
    sizes = np.bincount(components.ravel())
    active = components == (np.argmax(sizes[1:]) + 1)
    origins = np.argwhere(active)
    offsets = np.array([[0,0,0],[0,0,1],[0,1,0],[0,1,1],[1,0,0],[1,0,1],[1,1,0],[1,1,1]])
    vertices, index = np.unique((origins[:, None] + offsets).reshape(-1, 3), axis=0, return_inverse=True)
    subdivision = np.array([[0,1,3,7],[0,3,2,7],[0,2,6,7],[0,6,4,7],[0,4,5,7],[0,5,1,7]])
    cells = index.reshape(-1, 8)[:, subdivision].reshape(-1, 4)
    face_indices = np.array([[0,1,2],[0,3,1],[0,2,3],[1,3,2]])
    faces = cells[:, face_indices].reshape(-1, 3)
    _, inverse, multiplicity = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True)
    surface = faces[multiplicity[inverse] == 1]
    tets_mix = np.repeat(counts[active] / total[active, None], len(subdivision), axis=0)
    posterior = vertices[:, 2] <= vertices[:, 2].min() + 1
    # VICTRE uses x for the posterior-to-anterior direction.
    points = vertices[:, [1, 2, 0]] * spacing[[1, 0, 2]] * step * .001
    points -= points.mean(axis=0)
    fiber_axes = np.tile(np.eye(3)[:, :2], (len(origins), 1, 1))
    for i, block in enumerate(blocks[active]):
        fibers = np.argwhere(block == 88)[:, [1, 2, 0]] * spacing[[1, 0, 2]]
        if len(fibers) >= 4:
            _, axes = np.linalg.eigh(np.cov(fibers.T))
            fiber_axes[i] = axes[:, 1:]
    return points, cells, surface, np.flatnonzero(posterior), tets_mix, np.repeat(fiber_axes, len(subdivision), axis=0)


def phantom_benchmark(phantom, output, stretch):
    rest, cells, skin, attachment, mixture, fibers = phantom_mesh(phantom)
    model = GravityModel(rest, cells, mixture[:, 1] > .5, skin, attachment, stretch, mixture, fibers)
    points, report = model.solve()
    comparison = GravityModel(rest, cells, mixture[:, 1] > .5, skin, attachment, stretch, mixture)
    no_fibers, comparison_report = comparison.solve()
    report["without_directional_ligament_reinforcement"] = comparison_report
    report["surface_rms_difference_mm"] = float(1000*np.sqrt(np.mean(np.sum((points-no_fibers)[np.unique(skin)]**2, axis=1))))
    np.savez_compressed(
        output / "segmented-phantom.npz", rest=rest, settled=points, tets=cells,
        tissue_mix=mixture, skin=skin, attachment=attachment, fibers=fibers, settled_without_reinforcement=no_fibers,
    )
    report["tetrahedra"] = len(cells)
    report["skin_stretch"] = stretch
    report["reference_tissue_ml"] = dict(zip(TISSUES, (model.volumes @ mixture * 1e6).tolist()))
    (output / "segmented-phantom-benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phantom", type=Path, help="Use a sampled FDA VICTRE tissue-label grid")
    parser.add_argument("--skin-stretch", type=float, default=1., help="Unloaded membrane stretch multiplier for the phantom")
    args = parser.parse_args()
    if not .5 <= args.skin_stretch <= 1.8:
        parser.error("--skin-stretch must be between 0.5 and 1.8")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phantom:
        phantom_benchmark(args.phantom, args.output, args.skin_stretch)
        return
    rest, tets, glandular, skin, attachment = ews_mesh()
    initial_volume = np.abs(np.linalg.det(tetra_basis(rest, tets))).sum() / 6
    report = {}
    for name, target, stretch in (("F", 800., 1.), ("M", 2120., 1.), ("Z", 4350., 1.), ("M-stretch", 2120., 1.5)):
        scaled = rest * (target / (1e6*initial_volume))**(1/3)
        model = GravityModel(scaled, tets, glandular, skin, attachment, stretch)
        settled, report[name] = model.solve()
        np.savez_compressed(args.output / f"{name}.npz", rest=scaled, settled=settled, tets=tets, glandular=glandular, skin=skin, attachment=attachment)
        print(name, json.dumps(report[name]), flush=True)
        (args.output / "gravity-benchmark.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
