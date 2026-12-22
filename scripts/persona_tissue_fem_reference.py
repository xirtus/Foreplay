"""Independent, quasi-static tetrahedral compression reference for the matched cage."""

import argparse
import json
from pathlib import Path

import numpy as np

from persona_tissue_reference import DEPTH, FREE_FACE, read_fixture, validate_capture, write_json


class ElasticCage:
    def __init__(self, data, shear_pa, bulk_pa):
        self.rest = np.array(data["rest_points_m"], dtype=np.float64)
        self.tets = np.array(data["tetrahedra"])
        self.free = np.array([i for i in range(len(self.rest)) if i not in data["pinned_ids"]])
        self.x_dofs = np.arange(0, len(self.free) * 3, 3)
        self.rest_dofs = self.rest[self.free].flatten()
        self.shear = shear_pa
        self.bulk = bulk_pa
        rest_edges = self.edges(self.rest)
        self.rest_volume = np.linalg.det(rest_edges) / 6
        if np.any(self.rest_volume <= 0):
            raise ValueError("FEM rest tetrahedra need positive signed volume")
        self.inverse_rest = np.linalg.inv(rest_edges)

    def edges(self, points):
        corners = points[self.tets]
        return (corners[:, 1:] - corners[:, :1]).transpose((0, 2, 1))

    def points(self, dofs):
        result = self.rest.copy()
        result[self.free] = dofs.reshape((-1, 3))
        return result

    def response(self, dofs):
        deformation = self.edges(self.points(dofs)) @ self.inverse_rest
        volume_ratio = np.linalg.det(deformation)
        if np.any(volume_ratio <= 0) or not np.all(np.isfinite(volume_ratio)):
            return None
        inverse_transpose = np.linalg.inv(deformation).transpose((0, 2, 1))
        invariant = np.sum(deformation**2, axis=(1, 2))
        isochoric = volume_ratio ** (-2 / 3)
        dilatation = volume_ratio - 1
        energy = self.shear / 2 * (isochoric * invariant - 3) + self.bulk / 2 * dilatation**2
        stress = (
            self.shear * isochoric[:, None, None]
            * (deformation - invariant[:, None, None] / 3 * inverse_transpose)
            + (self.bulk * dilatation * volume_ratio)[:, None, None] * inverse_transpose
        )
        corner_gradient = (
            self.rest_volume[:, None, None] * stress @ self.inverse_rest.transpose((0, 2, 1))
        ).transpose((0, 2, 1))
        gradients = np.zeros_like(self.rest)
        np.add.at(gradients, self.tets[:, 1:].flatten(), corner_gradient.reshape((-1, 3)))
        np.add.at(gradients, self.tets[:, 0], -np.sum(corner_gradient, axis=1))
        return float(np.dot(self.rest_volume, energy)), gradients[self.free].flatten(), volume_ratio

    def project(self, dofs, plate):
        result = dofs.copy()
        result[self.x_dofs] = np.minimum(result[self.x_dofs], plate)
        return result

    def hessian(self, dofs, free):
        step_m = 1e-6
        columns = []
        for index in free:
            perturbation = np.zeros_like(dofs)
            perturbation[index] = step_m
            positive = self.response(dofs + perturbation)
            negative = self.response(dofs - perturbation)
            if positive is None or negative is None:
                raise ValueError("finite-difference Hessian stepped outside positive tetrahedra")
            columns.append((positive[1][free] - negative[1][free]) / (2 * step_m))
        hessian = np.column_stack(columns)
        return (hessian + hessian.T) / 2

    def solve(self, initial, plate, force_tolerance):
        dofs = self.project(initial, plate)
        for iteration in range(101):
            response = self.response(dofs)
            if response is None:
                raise ValueError("starting or accepted FEM candidate has inverted tetrahedra")
            energy, gradient, volume_ratio = response
            active = self.x_dofs[(dofs[self.x_dofs] >= plate - 1e-12) & (gradient[self.x_dofs] < 0)]
            free = np.setdiff1d(np.arange(len(dofs)), active)
            residual = max(0.0, float(np.max(np.abs(gradient[free]))))
            if residual <= force_tolerance:
                return dofs, {
                    "iterations": iteration, "energy_j": energy,
                    "projected_residual_n": residual, "active_points": int(len(active)),
                    "plate_reaction_n": float(-sum(gradient[active])),
                    "min_tet_volume_ratio": float(min(volume_ratio)),
                    "total_volume_ratio": float(np.dot(self.rest_volume, volume_ratio) / sum(self.rest_volume)),
                }
            hessian = self.hessian(dofs, free)
            eigenvalues = np.linalg.eigvalsh(hessian)
            damping = max(0.0, 1e-6 - eigenvalues[0])
            direction = np.zeros_like(dofs)
            direction[free] = np.linalg.solve(hessian + damping * np.eye(len(free)), -gradient[free])
            best = self.line_search(dofs, plate, energy, gradient, direction)
            if best is None:
                direction[free] = -gradient[free] / max(eigenvalues[-1], 1.0)
                best = self.line_search(dofs, plate, energy, gradient, direction)
            if best is None:
                raise ValueError(f"no decreasing feasible FEM step at projected residual {residual:.2g} N")
            dofs = best
        raise ValueError("projected Newton solve did not converge")

    def line_search(self, dofs, plate, energy, gradient, direction):
        for exponent in range(30):
            candidate = self.project(dofs + direction * 2.0**-exponent, plate)
            change = float(np.dot(gradient, candidate - dofs))
            if change >= 0:
                continue
            response = self.response(candidate)
            if response is not None and response[0] <= energy + 1e-4 * change + 1e-15:
                return candidate
        return None


def sweep(cage, samples, tolerance):
    dofs = cage.rest_dofs
    output = []
    rim = list(FREE_FACE)
    for label, frame in samples:
        plate = frame["indenter_x_m"]
        dofs, diagnostics = cage.solve(dofs, plate, tolerance)
        points = cage.points(dofs)
        output.append({
            "label": label, "source_tick": frame["tick"], "plate_x_m": plate,
            "points_m": points.tolist(), "diagnostics": diagnostics,
            "indenter_compression_fraction": max(0.0, 1 - plate / DEPTH),
            "rim_lateral_bulge_mm": 500 * float(np.ptp(points[rim, 2]) - np.ptp(cage.rest[rim, 2])),
            "max_penetration_mm": 1000 * max(0.0, float(max(points[:, 0])) - plate),
        })
    return output


def check_gradient(cage, point):
    dofs = point[cage.free].flatten()
    value = cage.response(dofs)
    perturbation = np.eye(len(dofs)) * 1e-7
    numerical = np.array([
        (cage.response(dofs + step)[0] - cage.response(dofs - step)[0]) / (2e-7)
        for step in perturbation
    ])
    maximum_error_n = float(np.max(np.abs(numerical - value[1])))
    if maximum_error_n > 1e-6:
        raise ValueError(f"elastic gradient finite difference mismatch: {maximum_error_n:.2g} N")
    return maximum_error_n


def verify(cage, poses, repeat, tolerance):
    max_pose_change_m = max(
        float(np.max(np.linalg.norm(np.array(a["points_m"]) - b["points_m"], axis=1)))
        for a, b in zip(poses, repeat, strict=True)
    )
    if max_pose_change_m > 1e-7:
        raise ValueError(f"tightening the equilibrium tolerance moves a point by {max_pose_change_m:.2g} m")
    for pose in poses:
        diagnostics = pose["diagnostics"]
        if (
            pose["max_penetration_mm"] > 1e-7 or diagnostics["min_tet_volume_ratio"] <= 0
            or diagnostics["projected_residual_n"] > tolerance
            or not np.all(np.isfinite(pose["points_m"]))
        ):
            raise ValueError("FEM sample failed plane, inversion, finiteness or stationarity gate")
        fixed = np.setdiff1d(np.arange(len(cage.rest)), cage.free)
        if not np.array_equal(np.array(pose["points_m"])[fixed], cage.rest[fixed]):
            raise ValueError("FEM sample moved a hard pin")
    if poses[0]["rim_lateral_bulge_mm"] != 0 or poses[2]["rim_lateral_bulge_mm"] <= poses[1]["rim_lateral_bulge_mm"]:
        raise ValueError("static compression response did not bulge monotonically at sample points")
    if np.max(np.abs(np.array(poses[-1]["points_m"]) - cage.rest)) > 1e-7:
        raise ValueError("elastic unload did not return to rest")
    return max_pose_change_m * 1000


def run(data, digest, full_path):
    driver = data["driver"]
    ten_percent_plate = DEPTH * 0.9
    before, after = next(
        (a, b) for a, b in zip(driver, driver[1:])
        if a["indenter_x_m"] > ten_percent_plate >= b["indenter_x_m"]
    )
    fraction = (
        (before["indenter_x_m"] - ten_percent_plate)
        / (before["indenter_x_m"] - after["indenter_x_m"])
    )
    ten_percent = {"tick": before["tick"] + fraction, "indenter_x_m": ten_percent_plate}
    press = min(driver, key=lambda frame: frame["indenter_x_m"])
    poses = [("neutral", driver[0]), ("ten_percent_interpolated", ten_percent),
             ("twenty_percent", press), ("release", driver[-1])]
    tolerance = 1e-6
    shear_pa = 1_000.0
    materials = []
    for ratio in (20, 100, 500):
        cage = ElasticCage(data, shear_pa, shear_pa * ratio)
        initial = sweep(cage, poses, tolerance)
        refined = sweep(cage, poses, tolerance / 100)
        convergence_mm = verify(cage, initial, refined, tolerance)
        direct_press = sweep(cage, [poses[2]], tolerance / 100)[0]
        direct_vs_continued_mm = 1000 * float(np.max(np.linalg.norm(
            np.array(direct_press["points_m"]) - refined[2]["points_m"], axis=1,
        )))
        materials.append({
            "shear_pa": shear_pa, "bulk_pa": cage.bulk, "bulk_to_shear": ratio,
            "equilibrium_tolerance_n": tolerance, "refined_tolerance_n": tolerance / 100,
            "refinement_max_change_mm": convergence_mm,
            "gradient_max_finite_difference_error_n": check_gradient(cage, np.array(refined[2]["points_m"])),
            "direct_vs_continued_press_max_change_mm": direct_vs_continued_mm,
            "direct_press_energy_j": direct_press["diagnostics"]["energy_j"],
            "poses": refined,
        })
    report = {
        "schema": "foreplay.persona.tissue-quasistatic-fem/1",
        "fixture_sha256": digest,
        "solver": "isochoric Neo-Hookean tetrahedral FEM via projected Newton equilibrium",
        "numpy": np.__version__, "materials": materials,
    }
    if full_path:
        cage = ElasticCage(data, shear_pa, shear_pa * 100)
        path = sweep(cage, [("plate", frame) for frame in driver], tolerance)
        summary = {
            "samples": len(path), "material_bulk_to_shear": 100,
            "max_penetration_mm": max(sample["max_penetration_mm"] for sample in path),
            "min_tet_volume_ratio": min(sample["diagnostics"]["min_tet_volume_ratio"] for sample in path),
            "max_projected_residual_n": max(sample["diagnostics"]["projected_residual_n"] for sample in path),
            "max_release_residual_mm": float(1000 * np.max(np.abs(path[-1]["points_m"] - cage.rest))),
        }
        if (
            summary["max_penetration_mm"] > 1e-7 or summary["min_tet_volume_ratio"] <= 0
            or summary["max_projected_residual_n"] > tolerance or summary["max_release_residual_mm"] > 1e-4
        ):
            raise ValueError("full driver failed penetration, inversion, equilibrium or unload gate")
        report["quasistatic_path_summary"] = summary
        report["quasistatic_path"] = path
    return report


def compare_dwell(report, capture):
    path = report["quasistatic_path"]
    errors = sorted(
        1000 * float(np.linalg.norm(
            np.array(capture["samples"][tick]["points_m"][index]) - path[tick]["points_m"][index]
        ))
        for tick in range(300, 361) for index in FREE_FACE
    )
    return {
        "dwell_ticks": [300, 360], "foreplay_capture_provenance": capture["provenance"],
        "rim_error_p95_mm": errors[(95 * len(errors) + 99) // 100 - 1],
        "rim_error_max_mm": errors[-1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--full-path", action="store_true", help="solve every driver pose for the middle bulk modulus")
    parser.add_argument("--foreplay-capture", type=Path, help="compare a native tetrahedral capture during the static dwell")
    args = parser.parse_args()
    try:
        data, digest = read_fixture(args.fixture)
        report = run(data, digest, args.full_path or args.foreplay_capture is not None)
        if args.foreplay_capture:
            capture = validate_capture(json.loads(args.foreplay_capture.read_bytes()), digest, data)
            if capture["method"] != "foreplay" or capture["provenance"].get("solver") != "tetrahedral":
                raise ValueError("dwell comparison expects a native Foreplay tetrahedral capture")
            report["native_dwell_comparison"] = compare_dwell(report, capture)
        write_json(args.output, report)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
