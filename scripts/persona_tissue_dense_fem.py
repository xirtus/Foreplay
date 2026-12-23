"""Compare spatially refined elastic equilibria and the matched Foreplay shell."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize

from cook_persona_tissue_benchmark import cage_surface, grid_cage
from persona_tissue_fem_reference import ElasticCage, check_gradient
from persona_tissue_reference import DEPTH, HALF_WIDTH, read_fixture, write_json


SHEAR_PA = 1_000.0
BULK_PA = 100_000.0
DWELL = range(300, 361)


class DenseElasticCage(ElasticCage):
    """Evaluate the same energy using cofactors and batched nodal summation."""

    def __init__(self, data, shear_pa, bulk_pa):
        super().__init__(data, shear_pa, bulk_pa)
        self.element_vertices = self.tets.flatten()
        self.inverse_rest_transpose = self.inverse_rest.transpose(0, 2, 1)

    def response(self, dofs):
        deformation = self.edges(self.points(dofs)) @ self.inverse_rest
        a, b, c = deformation.transpose(2, 0, 1)
        cofactor = np.stack((np.cross(b, c), np.cross(c, a), np.cross(a, b)), axis=-1)
        ratio = np.sum(a * cofactor[..., 0], axis=-1)
        if np.any(ratio <= 0) or not np.all(np.isfinite(ratio)):
            return None
        invariant = np.sum(deformation**2, axis=(1, 2))
        isochoric = ratio ** (-2 / 3)
        dilatation = ratio - 1
        energy = self.shear / 2 * (isochoric * invariant - 3) + self.bulk / 2 * dilatation**2
        stress = (
            (deformation - cofactor * (invariant / (3 * ratio))[:, None, None])
            * (self.shear * isochoric)[:, None, None]
            + cofactor * (self.bulk * dilatation)[:, None, None]
        )
        gradients = (stress @ self.inverse_rest_transpose).transpose(0, 2, 1)
        gradients *= self.rest_volume[:, None, None]
        corners = np.concatenate((-gradients.sum(axis=1, keepdims=True), gradients), axis=1)
        nodal = np.stack([
            np.bincount(self.element_vertices, values, minlength=len(self.rest))
            for values in corners.reshape((-1, 3)).T
        ], axis=1)
        return float(self.rest_volume @ energy), nodal[self.free].flatten(), ratio


def compression_case(canonical, fraction):
    """Change the final plate depth while preserving motion timing and release clearance."""
    far = max(frame["indenter_x_m"] for frame in canonical["driver"])
    near = min(frame["indenter_x_m"] for frame in canonical["driver"])
    scale = (far - DEPTH * (1 - fraction)) / (far - near)
    return canonical | {"driver": [
        frame | {"indenter_x_m": far - (far - frame["indenter_x_m"]) * scale}
        for frame in canonical["driver"]
    ]}


def grid_fixture(canonical, cells):
    points, tets, pins, _ = grid_cage(canonical["rest_points_m"], cells)
    return canonical | {"rest_points_m": points, "tetrahedra": tets, "pinned_ids": pins}


def force_residual(cage, dofs, gradient, plate, contact_tolerance=1e-10):
    free = gradient.copy()
    normals = free[cage.x_dofs]
    active = dofs[cage.x_dofs] >= plate - contact_tolerance
    free[cage.x_dofs] = np.where(active, np.maximum(0, normals), normals)
    return float(np.max(abs(free)))


def equilibrium(cage, initial, plate, tolerance):
    scale = 1_000.0

    def objective(dofs):
        evaluated = cage.response(dofs)
        if evaluated is None:
            return float("inf"), np.zeros_like(dofs)
        energy, gradients, _ = evaluated
        return energy / scale, gradients / scale

    bounds = [(None, plate) if i % 3 == 0 else (None, None) for i in range(len(initial))]
    result = minimize(
        objective, initial, jac=True, bounds=bounds, method="L-BFGS-B",
        options={"maxiter": 3_000, "ftol": 0.0, "gtol": tolerance / scale,
                 "maxcor": 24, "maxls": 100},
    )
    evaluated = cage.response(result.x)
    if evaluated is None:
        raise ValueError("FEM optimizer ended in an inverted cage")
    energy, gradient, ratios = evaluated
    residual = force_residual(cage, result.x, gradient, plate)
    if residual > tolerance or max(result.x[cage.x_dofs]) > plate + 1e-10:
        raise ValueError(f"FEM did not equilibrate at plate {plate}: {residual:.2g} N ({result.message})")
    return result.x, {
        "energy_j": energy, "iterations": int(result.nit), "residual_n": residual,
        "minimum_tet_volume_ratio": float(min(ratios)),
        "total_volume_ratio": float(np.dot(ratios, cage.rest_volume) / sum(cage.rest_volume)),
    }


def face_probes(data):
    """Bind an 81-point common rest grid to the actual positive-X surface triangles."""
    points = np.asarray(data["rest_points_m"])
    triangles = np.array(cage_surface(data["tetrahedra"])).reshape((-1, 3))
    triangles = triangles[np.all(np.isclose(points[triangles, 0], DEPTH, atol=1e-12), axis=1)]
    face = points[triangles][:, :, 1:]
    edge = (face[:, 1:] - face[:, :1]).transpose((0, 2, 1))
    inverse = np.linalg.inv(edge)
    indices = []
    weights = []
    for y in np.linspace(-HALF_WIDTH, HALF_WIDTH, 9):
        for z in np.linspace(-HALF_WIDTH, HALF_WIDTH, 9):
            uv = (inverse @ (np.array([y, z]) - face[:, 0])[:, :, None])[:, :, 0]
            barycentric = np.column_stack((1 - uv.sum(axis=1), uv))
            eligible = np.flatnonzero(np.min(barycentric, axis=1) >= -1e-10)
            if not eligible.size:
                raise ValueError("free face does not cover a common fixture landmark")
            index = eligible[0]
            indices.append(triangles[index])
            weights.append(barycentric[index])
    return np.asarray(indices), np.asarray(weights)


def surface_points(points, binding):
    indices, weights = binding
    return np.sum(points[..., indices, :] * weights[..., None], axis=-2)


def point_errors(a, b):
    error = np.linalg.norm(a - b, axis=-1).flatten() * 1000
    return {
        "p95_mm": float(np.quantile(error, 0.95, method="higher")),
        "max_mm": float(max(error)),
    }


def check_dense_gradient(cage, point):
    """Use directional differences to bound the verifier cost of fine reference meshes."""
    dofs = point[cage.free].flatten()
    if len(dofs) <= 1_000:
        return check_gradient(cage, point)
    _, gradient, _ = cage.response(dofs)
    generator = np.random.default_rng(13)
    directions = generator.choice((-1.0, 1.0), size=(24, len(dofs))) / np.sqrt(len(dofs))
    step = 1e-7
    errors = []
    for direction in directions:
        positive = cage.response(dofs + step * direction)[0]
        negative = cage.response(dofs - step * direction)[0]
        errors.append(abs((positive - negative) / (2 * step) - gradient @ direction))
    maximum_error = float(max(errors))
    if maximum_error > 1e-6:
        raise ValueError(f"elastic directional derivative mismatch: {maximum_error:.2g} N")
    return maximum_error


def static_case(cage, canonical, initial=None):
    plate = min(frame["indenter_x_m"] for frame in canonical["driver"])
    tolerance = 1e-6 if len(cage.tets) > 6_000 else 1e-5
    steps = []
    if initial is None:
        dofs = cage.rest_dofs.copy()
        old = DEPTH
        for next_plate in np.linspace(DEPTH, plate, 5)[1:]:
            # A feasible affine seed avoids collapsing front cells as the plate moves.
            dofs[cage.x_dofs] *= next_plate / old
            dofs, state = equilibrium(cage, dofs, next_plate, tolerance)
            steps.append(state)
            old = next_plate
    else:
        dofs, state = equilibrium(cage, cage.project(initial, plate), plate, tolerance)
        steps.append(state)
    tight, result = equilibrium(cage, dofs, plate, tolerance / 5)
    points = cage.points(tight)
    sensitivity = point_errors(cage.points(dofs), points)
    if sensitivity["max_mm"] > 0.005:
        raise ValueError(f"remaining optimizer tolerance changes the shape by {sensitivity['max_mm']:.6g} mm")
    return points, {
        "plate_x_m": plate, "continuation": steps, "tight_equilibrium": result,
        "optimizer_refinement": sensitivity, "coarse_grid_seed": initial is not None,
        "gradient_max_finite_difference_error_n": check_dense_gradient(cage, points),
        "gradient_finite_difference_kind": "coordinate" if len(dofs) <= 1_000 else "24 directions",
    }


def runtime_case(data, cage, binding, reference, runtime_dir, cells):
    fixture_bytes = (runtime_dir / f"grid-{cells}.json").read_bytes()
    fixture = json.loads(fixture_bytes)
    capture = json.loads((runtime_dir / f"grid-{cells}-capture.json").read_bytes())
    digest = hashlib.sha256(fixture_bytes).hexdigest()
    if capture["fixture_sha256"] != digest or fixture != data:
        raise ValueError("Foreplay capture geometry or driver differs from the comparison grid")
    provenance = capture["provenance"]
    if provenance["solver_config"]["elastic_material"] != {"shear_pa": SHEAR_PA, "bulk_pa": BULK_PA}:
        raise ValueError("Foreplay capture uses a different elastic material")
    if provenance["indenter_outward_anchor_space"] != [1, 0, 0]:
        raise ValueError("surface comparison expects the aligned positive X plate")
    samples = capture["samples"]
    if len(samples) != len(data["driver"]) or any(sample["tick"] != i for i, sample in enumerate(samples)):
        raise ValueError("Foreplay capture needs every ordered driver sample")
    path = np.array([sample["points_m"] for sample in samples])
    if path.shape != (len(data["driver"]), len(cage.rest), 3) or not np.isfinite(path).all():
        raise ValueError("Foreplay capture has invalid point positions")
    rest_volumes = np.linalg.det(cage.edges(cage.rest))
    minimum_ratio = min(
        float(np.min(np.linalg.det(cage.edges(points)) / rest_volumes)) for points in path
    )
    plate_path = np.array([frame["indenter_x_m"] for frame in data["driver"]])
    max_path_penetration = float(1000 * max(0, np.max(path[..., 0].max(axis=1) - plate_path)))
    positions = path[DWELL.start:DWELL.stop]
    plate = data["driver"][DWELL.start]["indenter_x_m"]
    peak_penetration_mm = float(max(0, np.max(positions[..., 0] - plate)) * 1000)
    final = positions[-1, cage.free].flatten()
    evaluated = cage.response(final)
    if evaluated is None:
        raise ValueError("Foreplay dwell ends with a nonpositive signed FEM volume")
    energy, gradient, ratios = evaluated
    current = surface_points(positions, binding)
    expected = surface_points(reference, binding)
    return {
        "fixture_sha256": digest, "provenance": provenance,
        "dwell_surface_error": point_errors(current, expected),
        "last_dwell_surface_error": point_errors(current[-1], expected),
        "last_dwell_surface_m": current[-1].tolist(),
        "last_dwell_energy_j": energy,
        "last_dwell_residual_n": force_residual(cage, final, gradient, plate, 2e-6),
        "last_dwell_minimum_tet_volume_ratio": float(min(ratios)),
        "max_dwell_penetration_mm": peak_penetration_mm,
        "min_path_tet_volume_ratio": minimum_ratio,
        "max_path_penetration_mm": max_path_penetration,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cells", type=int, nargs="+", default=[4, 6, 8])
    parser.add_argument("--compression-fraction", type=float,
                        help="replace the canonical 20%% plate travel with a held-out compression fraction")
    parser.add_argument("--max-spatial-p95-mm", type=float,
                        help="fail if the two finest meshes exceed this surface difference")
    parser.add_argument("--runtime-dir", type=Path,
                        help="matched dense fixture and scalar production capture directory")
    parser.add_argument("--candidate-runtime-dir", action="append", type=Path, default=[],
                        help="another matched production capture directory, named by its final path segment")
    args = parser.parse_args()
    if any(n < 2 or n % 2 for n in args.cells) or sorted(set(args.cells)) != args.cells:
        parser.error("--cells must be strictly increasing positive even grid sizes")
    if args.max_spatial_p95_mm is not None and not (
        len(args.cells) >= 2 and np.isfinite(args.max_spatial_p95_mm) and args.max_spatial_p95_mm > 0
    ):
        parser.error("--max-spatial-p95-mm requires two meshes and a positive finite threshold")
    canonical, digest = read_fixture(args.fixture)
    if args.compression_fraction is not None:
        if not 0 < args.compression_fraction <= 0.25:
            parser.error("--compression-fraction must be greater than 0 and at most 0.25")
        canonical = compression_case(canonical, args.compression_fraction)
    cases = []
    surfaces = []
    previous = None
    for cells in args.cells:
        data = grid_fixture(canonical, cells)
        fine = cells > 10
        cage = (DenseElasticCage if fine else ElasticCage)(data, SHEAR_PA, BULK_PA)
        binding = face_probes(data)
        seed = previous(cage.rest[cage.free]).flatten() if fine and previous is not None else None
        reference, static = static_case(cage, canonical, seed)
        if fine:
            exact = ElasticCage(data, SHEAR_PA, BULK_PA)
            dofs = reference[cage.free].flatten()
            _, gradient, _ = exact.response(dofs)
            residual = force_residual(exact, dofs, gradient, static["plate_x_m"])
            if residual > 2e-7:
                raise ValueError(f"independent fine-grid force residual exceeds tolerance: {residual:.2g} N")
            static["verified_force_residual_n"] = residual
        surface = surface_points(reference, binding)
        result = {
            "cells_per_axis": cells, "points": len(cage.rest), "tetrahedra": len(cage.tets),
            "static": static, "points_m": reference.tolist(),
            "rest_surface_m": surface_points(cage.rest, binding).tolist(),
            "equilibrium_surface_m": surface.tolist(),
        }
        if args.runtime_dir and (args.runtime_dir / f"grid-{cells}-capture.json").is_file():
            result["foreplay"] = runtime_case(data, cage, binding, reference, args.runtime_dir, cells)
        candidates = {
            path.name: runtime_case(data, cage, binding, reference, path, cells)
            for path in args.candidate_runtime_dir if (path / f"grid-{cells}-capture.json").is_file()
        }
        if candidates:
            result["foreplay_candidates"] = candidates
        if surfaces:
            result["surface_delta_from_previous_grid"] = point_errors(surface, surfaces[-1])
        cases.append(result)
        surfaces.append(surface)
        axes = [np.linspace(lo, hi, cells + 1) for lo, hi in zip(cage.rest.min(axis=0), cage.rest.max(axis=0))]
        previous = RegularGridInterpolator(axes, reference.reshape(cells + 1, cells + 1, cells + 1, 3))
    write_json(args.output, {
        "schema": "foreplay.persona.tissue-spatial-fem/1",
        "fixture_sha256": digest, "numpy": np.__version__, "scipy": scipy.__version__,
        "shear_pa": SHEAR_PA, "bulk_pa": BULK_PA, "dwell_ticks": [DWELL.start, DWELL.stop - 1],
        "compression_fraction": 1 - min(frame["indenter_x_m"] for frame in canonical["driver"]) / DEPTH,
        "surface_landmarks": "81 common rest points on the positive X cage surface",
        "grids": cases,
    })
    if args.max_spatial_p95_mm is not None:
        actual = cases[-1]["surface_delta_from_previous_grid"]["p95_mm"]
        if actual > args.max_spatial_p95_mm:
            parser.exit(1, f"Finest-grid surface difference {actual:.3f} mm exceeds the spatial gate.\n")


if __name__ == "__main__":
    main()
