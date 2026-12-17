"""Run the targeted PCA box comparison on independently partitioned hover trajectories."""

import argparse
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat
from scipy.stats import binomtest

from calibration import calibrate_scores
from ddreach_baseline import digest
from regime_calibration import calibrate_regimes, directional_radius_scores, fit_regime_scales
from research_numerics import error_supports, load_geometries


class Experiment:
    def __init__(self, root):
        self.root = root
        self.folder = Path(__file__).resolve().parent
        self.config_path = self.folder / "protocol.json"
        self.protocol = json.loads(self.config_path.read_text())
        self.coverage = self.protocol["target"]

        family = root / "output/training/hover_family_v2"
        entries = json.loads((family / "manifest.json").read_text())["segments"]
        self.models = []
        for entry in entries:
            file = family / entry["refit_file"]
            if digest(file) != entry["refit_sha256"]:
                raise ValueError(f"Changed predictor {file}")
            self.models.append(loadmat(file))

        self.geometry = load_geometries(root)["pca_box"]
        base = root / "output/research_completion_v1"
        with np.load(base / "directional_bounds/bounds.npz") as cache:
            self.directional = {k: cache[k] for k in ("time", "directions", "lower", "upper")}
        self.direction_labels = [
            entry["name"] for entry in json.loads(
                (root / "configs/research_completion_v1.json").read_text()
            )["verification_directions"]
        ]
        with np.load(base / "scores.npz") as scores:
            self.original_radius = calibrate_scores(scores["calibration_01_pca_box"], self.coverage).threshold
            self.old_initials = scores["initial_states"]

    def load_case(self, name, part):
        path = self.folder / "inputs" / f"{name}.mat"
        sample = loadmat(path, simplify_cells=True)["samples"]
        target = self.protocol["cases"].get(name, self.protocol["probe"])
        if sample["metadata"]["seed"] != target["seed"]:
            raise ValueError(f"Unexpected seed for {name}")
        rho = np.zeros(12)
        if name == self.protocol["probe"]["name"]:
            rho[3:6], rho[9:12] = target["force_persistence"], target["torque_persistence"]
        else:
            rho[np.asarray(target["affected_axes_1_based"], dtype=int)-1] = target["persistence"]
        np.testing.assert_array_equal(sample["metadata"]["rho"], rho)
        np.testing.assert_allclose(sample["time"], self.directional["time"], atol=1e-12)
        fit, tune, cal, test = (
            self.protocol[f"{role}_count_per_regime"]
            for role in ("fit", "tune", "calibration", "test")
        )
        selections = {
            "prepare": slice(0, fit+tune+cal),
            "evaluate": slice(fit+tune+cal, fit+tune+cal+test)
        }
        if name == self.protocol["probe"]["name"]:
            if part != "evaluate":
                raise ValueError("The probe is reserved for evaluation")
            expected = test
            select = slice(None)
        else:
            expected = fit+tune+cal+test
            select = selections[part]
        x = sample["initial_states"]
        y = sample["states"]
        if x.shape != (12, expected) or y.shape != (12, 101, expected):
            raise ValueError(f"Unexpected dimensions in {name}")
        x = x[:, select].T.copy()
        y = y[:, 1:, select].transpose(2, 1, 0).copy()
        if not np.isfinite(y).all() or not np.all(np.abs(x[:, :6]) <= .2) or not np.all(x[:, 6:] == 0):
            raise ValueError("Invalid trajectories or initial state outside the surrogate domain")
        return x, y

    def projected_errors(self, x, y):
        prediction = np.stack([
            np.maximum(x @ net["W1"].T + net["b1"].ravel(), 0) @ net["W2"].T + net["b2"].ravel()
            for net in self.models
        ], axis=1)
        return np.einsum("ntd,tdk->ntk", y-prediction-self.geometry["center"], self.geometry["basis"])

    def envelope(self, scales, radius):
        cache = self.directional
        a, b = error_supports(**{**self.geometry, "scales": scales}, directions=cache["directions"], radius=radius)
        lower, upper = cache["lower"].copy(), cache["upper"].copy()
        lower[1:] += a
        upper[1:] += b
        return lower, upper

    def measurements(self, scales, radius):
        lower, upper = self.envelope(scales, radius)
        integrated = np.trapezoid(upper-lower, self.directional["time"], axis=0)
        limits = np.maximum(np.abs(lower[1:]), np.abs(upper[1:])).max(axis=0)
        return integrated, limits

    def prepare(self):
        path = self.folder / "frozen_calibration.json"
        if path.exists():
            raise FileExistsError(path)
        fit_count = self.protocol["fit_count_per_regime"]
        tune_end = fit_count+self.protocol["tune_count_per_regime"]
        by_role = {role: {} for role in ("fit", "tune", "calibration")}
        inputs = [self.old_initials]
        for name in self.protocol["cases"]:
            x, y = self.load_case(name, "prepare")
            inputs.append(x)
            e = self.projected_errors(x, y)
            by_role["fit"][name], by_role["tune"][name], by_role["calibration"][name] = np.split(
                e, [fit_count, tune_end]
            )
        combined = np.concatenate(inputs)
        if len(np.unique(combined, axis=0)) != len(combined):
            raise ValueError("Repeated development or calibration initial states")

        original = self.geometry["scales"]
        scales_by_name = {"nominal_only": original}
        methods = {"nominal_only": {"radius": self.original_radius}}
        for label, members in self.protocol["families"].items():
            uniform_key, targeted_key = f"{label}_uniform", f"{label}_targeted"
            reference, _ = self.calibrate(by_role["tune"], members, original)
            reference_width = self.measurements(original, reference)[0][:12]
            selection = {"quantile": None, "fit_weight": 0., "tuning_width_ratio": 1.}
            attempts = [selection]
            selected_scales = original
            for q, weight in itertools.product(self.protocol["fitting_quantiles"], self.protocol["fit_weights"]):
                candidate = fit_regime_scales([by_role["fit"][name] for name in members], original, q, weight)
                radius, _ = self.calibrate(by_role["tune"], members, candidate)
                width = self.measurements(candidate, radius)[0][:12]
                row = {"quantile": q, "fit_weight": weight, "tuning_width_ratio": float(np.mean(width/reference_width))}
                attempts.append(row)
                if row["tuning_width_ratio"] < selection["tuning_width_ratio"]:
                    selected_scales, selection = candidate, row
            scales_by_name[uniform_key] = original
            scales_by_name[targeted_key] = selected_scales
            for key in (uniform_key, targeted_key):
                radius, calibrations = self.calibrate(by_role["calibration"], members, scales_by_name[key])
                methods[key] = {
                    "radius": radius, "covered_families": members,
                    "regime_calibrations": {name: asdict(row) for name, row in calibrations.items()}
                }
            methods[targeted_key]["selection"] = selection
            methods[targeted_key]["tuning_candidates"] = attempts
            print(f"{label} selected {selection}", flush=True)
        shape_file = self.folder / "frozen_scales.npz"
        np.savez_compressed(shape_file, **scales_by_name, prepare_initials=combined)
        frozen = {
            "protocol_sha256": digest(self.config_path), "frozen_scales_sha256": digest(shape_file),
            "methods": methods
        }
        path.write_text(json.dumps(frozen, indent=2) + "\n")

    def calibrate(self, projected, members, scales, confidence=None):
        scores = {name: (np.abs(projected[name])/scales).max(axis=(1, 2)) for name in members}
        return calibrate_regimes(scores, self.coverage, confidence=confidence)

    def directions_at_radius_one(self, scales):
        lower, upper = error_supports(
            **{**self.geometry, "scales": scales}, directions=self.directional["directions"], radius=1.
        )
        return (lower+upper)/2, (upper-lower)/2

    def calibrate_directional(self, targets, members, scales, confidence=None):
        center, half_width = self.directions_at_radius_one(scales)
        bounds = self.directional
        scores = {
            name: directional_radius_scores(targets[name], bounds["lower"][1:], bounds["upper"][1:],
                                             center, half_width)
            for name in members
        }
        return calibrate_regimes(scores, self.coverage, confidence=confidence)

    def prepare_directional(self):
        path = self.folder / "frozen_directional.json"
        if path.exists() or (self.folder / "evaluation.json").exists():
            raise FileExistsError("Directional fitting and calibration must precede the evaluation")
        fit_count = self.protocol["fit_count_per_regime"]
        tune_end = fit_count + self.protocol["tune_count_per_regime"]
        fit, tune, calibration = {}, {}, {}
        for name in self.protocol["cases"]:
            x, y = self.load_case(name, "prepare")
            fit[name] = self.projected_errors(x[:fit_count], y[:fit_count])
            projected = np.einsum("ntd,jd->ntj", y[fit_count:], self.directional["directions"])
            tune[name], calibration[name] = np.split(projected, [tune_end-fit_count])

        original = self.geometry["scales"]
        scales_by_name, methods = {}, {}
        for label, members in self.protocol["families"].items():
            reference, _ = self.calibrate_directional(tune, members, original)
            reference_width = self.measurements(original, reference)[0][:12]
            selection = {"quantile": None, "fit_weight": 0., "tuning_width_ratio": 1.}
            attempts = [selection]
            best_scales = original
            for q, weight in itertools.product(self.protocol["fitting_quantiles"], self.protocol["fit_weights"]):
                candidate = fit_regime_scales([fit[name] for name in members], original, q, weight)
                radius, _ = self.calibrate_directional(tune, members, candidate)
                width = self.measurements(candidate, radius)[0][:12]
                row = {"quantile": q, "fit_weight": weight, "tuning_width_ratio": float(np.mean(width/reference_width))}
                attempts.append(row)
                if row["tuning_width_ratio"] < selection["tuning_width_ratio"]:
                    best_scales, selection = candidate, row
            for shape, scales in (("original", original), ("targeted", best_scales)):
                key = f"{label}_directional_{shape}"
                scales_by_name[key] = scales
                radius, calibrations = self.calibrate_directional(calibration, members, scales)
                methods[key] = {"radius": radius, "construction": "directional_polyhedron", "covered_families": members,
                                "regime_calibrations": {name: asdict(row) for name, row in calibrations.items()}}
                if shape == "targeted":
                    methods[key].update(selection=selection, tuning_candidates=attempts)
            print(f"{label} directional selected {selection}", flush=True)
        scales_path = self.folder / "frozen_directional_scales.npz"
        np.savez_compressed(scales_path, **scales_by_name)
        path.write_text(json.dumps({
            "methods": methods, "protocol_sha256": digest(self.config_path),
            "frozen_scales_sha256": digest(scales_path)
        }, indent=2) + "\n")

    def prepare_confident(self):
        path = self.folder / "frozen_confident.json"
        if path.exists() or (self.folder / "evaluation.json").exists():
            raise FileExistsError("Confidence calibration must precede the evaluation")
        sources = [self.folder / f"frozen_{kind}.json" for kind in ("calibration", "directional")]
        tune_end = self.protocol["fit_count_per_regime"] + self.protocol["tune_count_per_regime"]
        residual, targets = {}, {}
        for name in self.protocol["cases"]:
            x, y = self.load_case(name, "prepare")
            x, y = x[tune_end:], y[tune_end:]
            residual[name] = self.projected_errors(x, y)
            targets[name] = np.einsum("ntd,jd->ntj", y, self.directional["directions"])
        methods = {}
        with np.load(self.folder / "frozen_directional_scales.npz") as shapes:
            for label, members in self.protocol["families"].items():
                original_key = f"{label}_uniform"
                directional_key = f"{label}_directional_targeted"
                for key, result, construction in (
                    (original_key, self.calibrate(residual, members, self.geometry["scales"], .95),
                     "inflated_segment_images"),
                    (directional_key, self.calibrate_directional(targets, members, shapes[directional_key], .95),
                     "directional_polyhedron")
                ):
                    radius, estimates = result
                    methods[f"{key}_95conf"] = {
                        "radius": radius, "construction": construction, "confidence": .95,
                        "covered_families": members, "geometry_of": key,
                        "regime_calibrations": {name: asdict(row) for name, row in estimates.items()},
                    }
        path.write_text(json.dumps({
            "methods": methods, "protocol_sha256": digest(self.config_path),
            "parent_sha256": {source.name: digest(source) for source in sources},
        }, indent=2) + "\n")

    def evaluate(self):
        frozen = json.loads((self.folder / "frozen_calibration.json").read_text())
        shape_file = self.folder / "frozen_scales.npz"
        if digest(self.config_path) != frozen["protocol_sha256"] or digest(shape_file) != frozen["frozen_scales_sha256"]:
            raise ValueError("Protocol or fitted scales changed after calibration")
        with np.load(shape_file) as shapes:
            prior = shapes["prepare_initials"]
            all_scales = {name: shapes[name] for name in frozen["methods"]}
        extras = self.folder / "frozen_directional.json"
        if extras.exists():
            directional = json.loads(extras.read_text())
            shapes_path = self.folder / "frozen_directional_scales.npz"
            if digest(self.config_path) != directional["protocol_sha256"] or digest(shapes_path) != directional["frozen_scales_sha256"]:
                raise ValueError("Directional protocol or fitted scales changed after calibration")
            frozen["methods"].update(directional["methods"])
            with np.load(shapes_path) as shapes:
                all_scales.update({name: shapes[name] for name in directional["methods"]})
        confident_path = self.folder / "frozen_confident.json"
        if confident_path.exists():
            confident = json.loads(confident_path.read_text())
            if digest(self.config_path) != confident["protocol_sha256"] or any(
                digest(self.folder/name) != expected for name, expected in confident["parent_sha256"].items()
            ):
                raise ValueError("A source used in confidence calibration has changed")
            frozen["methods"].update(confident["methods"])
            for name, method in confident["methods"].items():
                all_scales[name] = all_scales[method["geometry_of"]]
        evaluations, measurement = {}, {}
        initials = [prior]
        for name, scales in all_scales.items():
            radius = frozen["methods"][name]["radius"]
            width, limits = self.measurements(scales, radius)
            measurement[name] = {"integrated_width": dict(zip(self.direction_labels, width.tolist())),
                                 "symmetric_boundary": dict(zip(self.direction_labels, limits.tolist()))}
        for condition in (*self.protocol["cases"], self.protocol["probe"]["name"]):
            x, y = self.load_case(condition, "evaluate")
            initials.append(x)
            e = self.projected_errors(x, y)
            targets = np.einsum("ntd,jd->ntj", y, self.directional["directions"])
            for method, scales in all_scales.items():
                radius = frozen["methods"][method]["radius"]
                local = (np.abs(e)/scales).max(axis=-1)
                lower, upper = self.envelope(scales, radius)
                directional_misses = (targets < lower[None, 1:]-1e-9) | (targets > upper[None, 1:]+1e-9)
                outside = directional_misses.any(axis=(1, 2))
                direct = (local <= radius).all(axis=1)
                if np.any(outside & direct):
                    raise ValueError("Inconsistent inclusion and exclusion")
                construction = frozen["methods"][method].get("construction", "inflated_segment_images")
                if construction == "directional_polyhedron":
                    center, half_width = self.directions_at_radius_one(scales)
                    scores = directional_radius_scores(
                        targets, self.directional["lower"][1:], self.directional["upper"][1:], center, half_width
                    )
                    direct = scores <= radius
                    if not np.array_equal(outside, ~direct):
                        raise ValueError("Directional score disagrees with direct membership")
                included, excluded = int(direct.sum()), int(outside.sum())
                counts = directional_misses.any(axis=1).sum(axis=0)
                evaluations.setdefault(method, {})[condition] = {
                    "trajectories": len(x), "construction": construction,
                    "confirmed_inside": included, "outside_by_support": excluded,
                    "unresolved": len(x)-excluded-included,
                    "outside_by_direction": {d: int(n) for d, n in zip(self.direction_labels, counts) if n},
                    "one_sided_p_for_undercoverage": binomtest(excluded, len(x), 1-self.coverage, alternative="greater").pvalue,
                    "one_sided_lower_95_for_coverage": binomtest(
                        included, len(x), alternative="greater"
                    ).proportion_ci().low
                }
            print(condition, {method: (rows[condition]["confirmed_inside"], rows[condition]["outside_by_support"])
                              for method, rows in evaluations.items()}, flush=True)
        combined = np.concatenate(initials)
        if len(np.unique(combined, axis=0)) != len(combined):
            raise ValueError("Repeated development, calibration, or evaluation initial states")
        result = {"method_geometry": measurement, "holdout": evaluations}
        (self.folder / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "prepare_directional", "prepare_confident", "evaluate"))
    app = Experiment(Path.cwd())
    getattr(app, parser.parse_args().stage)()
