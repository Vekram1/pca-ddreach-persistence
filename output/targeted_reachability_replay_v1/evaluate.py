"""Evaluate the existing directional repairs on fresh torque-persistence cohorts."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.stats import binomtest

from ddreach_baseline import digest
from regime_calibration import directional_radius_scores
from research_numerics import error_supports, load_geometries


def envelope_scores(path_values, cache, geometry, radius):
    a, b = error_supports(**geometry, directions=cache["directions"], radius=1.)
    center, half = (a+b)/2, (b-a)/2
    lower, upper = cache["lower"][1:], cache["upper"][1:]
    scores = directional_radius_scores(path_values, lower, upper, center, half)
    inside = scores <= radius
    explicit = (
        (path_values >= lower+center-radius*half)
        & (path_values <= upper+center+radius*half)
    ).all(axis=(1, 2))
    np.testing.assert_array_equal(inside, explicit)
    return inside


def evaluate(root, study):
    protocol = json.loads((study/"protocol.json").read_text())
    for line in (study/"frozen_source_hashes.txt").read_text().splitlines():
        expected, source = line.split(maxsplit=1)
        if digest(root/source) != expected:
            raise ValueError(f"Frozen source changed: {source}")
    prior = root/"output/targeted_reachability_v1"
    with np.load(prior/"frozen_scales.npz") as arrays:
        initials = [arrays["prepare_initials"]]
    prior_configs = json.loads((prior/"protocol.json").read_text())
    for name in (*prior_configs["cases"], prior_configs["probe"]["name"]):
        previous = loadmat(prior/"inputs"/f"{name}.mat", simplify_cells=True)["samples"]
        initials.append(previous["initial_states"][:, -prior_configs["test_count_per_regime"]:].T)

    with np.load(root/"output/research_completion_v1/directional_bounds/bounds.npz") as arrays:
        cache = {key: arrays[key] for key in ("time", "lower", "upper", "directions")}
    geometry = load_geometries(root)["pca_box"]
    repairs = json.loads((prior/"frozen_confident.json").read_text())["methods"]
    nominal = json.loads((prior/"frozen_calibration.json").read_text())["methods"]["nominal_only"]["radius"]
    selected = {}
    for label in ("force_and_torque", "including_stress"):
        selected[label] = repairs[f"{label}_directional_targeted_95conf"]
    with np.load(prior/"frozen_directional_scales.npz") as arrays:
        scales = {key: arrays[method["geometry_of"]] for key, method in selected.items()}
    noise_audit, rows = {}, []
    count = protocol["count"]
    for case in protocol["cases"]:
        name = case["name"]
        sample = loadmat(study/"inputs"/f"{name}.mat", simplify_cells=True)["samples"]
        x0, path = sample["initial_states"].T, sample["states"][:, 1:, :].transpose(2, 1, 0)
        if x0.shape!=(count,12) or path.shape!=(count,100,12):
            raise ValueError(f"Unexpected shape for {name}")
        if not np.isfinite(path).all() or not np.all(np.abs(x0[:, :6]) <= .2) or not np.all(x0[:, 6:] == 0):
            raise ValueError(f"Unexpected values or initial-domain mismatch for {name}")
        expected_rho = np.zeros(12)
        expected_rho[np.array(case["axes"], dtype=int)-1] = case["rho"] if case["axes"] else []
        np.testing.assert_array_equal(sample["metadata"]["rho"], expected_rho)
        assert sample["metadata"]["seed"] == case["seed"]
        np.testing.assert_allclose(sample["time"],cache["time"],atol=1e-12)
        noise = sample["derivative_noise"]
        ratio = noise.std(axis=(1, 2)) / sample["metadata"]["noise_std"]
        observed_rho = np.array([np.corrcoef(v[:-1].ravel(), v[1:].ravel())[0,1] for v in noise])
        assert abs(ratio-1).max()<.015 and abs(observed_rho-expected_rho).max()<.015
        noise_audit[name] = {"variance_scale_sd_ratio": ratio.tolist(), "lag_one_correlation": observed_rho.tolist()}
        initials.append(x0)
        projected = np.einsum("ntd,jd->ntj",path,cache["directions"])
        initial_outside = count-int(envelope_scores(projected,cache,geometry,nominal).sum())
        print(f"{name} original confirmed escapes: {initial_outside}",flush=True)
        for label,saved in selected.items():
            model={**geometry,"scales":scales[label]}
            inside=int(envelope_scores(projected,cache,model,saved["radius"]).sum())
            ci=binomtest(inside,count).proportion_ci()
            rows.append(dict(
                condition=name, original_flowpipe_confirmed_escapes=initial_outside,
                repair=label, inside=inside, outside=count-inside, n=count, inclusion=inside/count,
                interval_95_low=float(ci.low), interval_95_high=float(ci.high)
            ))
            print(f"  {label}: {inside}/{count}, 95% CI [{ci.low:.4f}, {ci.high:.4f}]",flush=True)
    combined=np.concatenate(initials)
    if len(np.unique(combined,axis=0))!=len(combined):
        raise ValueError("An initial state is repeated across saved and fresh experiments")
    (study/"results.json").write_text(json.dumps({"coverage":rows,"noise_audit":noise_audit},indent=2)+"\n")
    with (study/"coverage.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    evaluate(Path.cwd(),Path(__file__).resolve().parent)
