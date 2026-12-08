"""Generator compatibility, truth units, controls, and write protection."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
BASELINE = "eb407052d00bbc8ca026a202933d7d8e7fbbb5d6"
RAW = ROOT / "data/txrf-bruker-standards/raw"


@pytest.fixture(scope="module")
def generator():
    spec = importlib.util.spec_from_file_location("synthetic_generator_test", ROOT / "src/synthetic-gen.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def simple_dictionary():
    E = np.linspace(0.0, 12.0, 601)
    T = np.stack([np.exp(-0.5 * ((E - center) / 0.04) ** 2) for center in [1.74, 6.4, 8.05]])
    T /= T.sum(axis=1, keepdims=True)
    return {"energy_keV": E, "elements": ["Si", "Fe", "Cu"], "templates": T}


def clean_ranges(**changes):
    return {"offset_keV": 0, "gain": 0, "sigma64_keV": 0, "escape_frac": 0,
            "tail_frac": 0, **changes}


def test_legacy_generate_is_byte_identical_to_git_baseline(generator, tmp_path):
    old_source = subprocess.check_output(
        ["git", "show", f"{BASELINE}:src/synthetic-gen.py"], cwd=ROOT, text=True)
    scope = {"__name__": "original_generator", "__file__": str(ROOT / "src/synthetic-gen.py")}
    exec(compile(old_source, "git-baseline-synthetic-gen.py", "exec"), scope)
    expected = scope["generate"](4, 67, RAW, tmp_path / "baseline")
    actual = generator.generate(4, 67, RAW, tmp_path / "current")
    assert actual.read_bytes() == expected.read_bytes()


def test_null_controls_are_explicit_and_reproducible(generator, simple_dictionary):
    kwargs = dict(**simple_dictionary, ranges=clean_ranges(), control="null")
    first = generator.make_perturbed(60, 901002, **kwargs)
    second = generator.make_perturbed(60, 901002, **kwargs)
    assert set(first["control_kind"]) == {"blank", "si_absent", "si_present"}
    for key in ["counts", "expected", "background", "coef_pre_response", "coef_retained", "present"]:
        np.testing.assert_array_equal(first[key], second[key])
    assert first["nuisance"] == second["nuisance"]
    for i, kind in enumerate(first["control_kind"]):
        if kind == "blank":
            assert not first["present"][i].any()
        elif kind == "si_absent":
            assert not first["present"][i, 0]
        else:
            assert first["present"][i, 0]
    np.testing.assert_allclose(first["coef_retained"], first["coef_pre_response"], rtol=1e-12, atol=1e-8)


def test_noiseless_truth_counts_close_accounting(generator, simple_dictionary):
    out = generator.make_perturbed(7, 901001, **simple_dictionary, poisson=False)
    np.testing.assert_array_equal(out["counts"], out["expected"])
    np.testing.assert_allclose(out["expected"].sum(1),
                               out["coef_retained"].sum(1) + out["background"].sum(1), rtol=2e-14)
    for p in out["nuisance"]:
        assert p["a"] >= 0 and p["b"] >= 0
        assert p["a"] + 6.4 * p["b"] == pytest.approx(p["sigma64_keV"] ** 2)


def test_edge_loss_does_not_change_composition_or_get_renormalised(generator):
    E = np.arange(101) * 0.01
    T = np.zeros((2, len(E))); T[0, 2] = 1; T[1, 50] = 1
    out = generator.make_perturbed(2, 17, energy_keV=E, templates=T, elements=["Si", "Fe"],
        ranges=clean_ranges(offset_keV=-0.04, background_fraction=0), control="si_present", poisson=False)
    assert out["present"][:, 0].all()
    assert (out["coef_pre_response"][:, 0] > 0).all()
    np.testing.assert_allclose(out["coef_retained"][:, 0], 0, atol=1e-8)
    np.testing.assert_allclose(out["coef_retained"][:, 1], out["coef_pre_response"][:, 1], rtol=1e-12)
    np.testing.assert_allclose(out["counts"].sum(1), out["coef_retained"].sum(1), rtol=1e-12)


def test_native_templates_keep_crop_loss(generator):
    E = 1.5016 + np.arange(1300) * 0.01
    actual_E, names, templates = generator._native_templates(RAW, E)
    np.testing.assert_array_equal(actual_E, E)
    assert (templates.sum(1) <= 1 + 1e-10).all()
    assert templates[names.index("Mg")].sum() < 0.05


def test_new_products_refuse_overwrite_and_record_truth(generator, simple_dictionary, tmp_path):
    paths = generator.generate_perturbed(3, 19, RAW, tmp_path,
        **simple_dictionary, ranges=clean_ranges(), control="null")
    before = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    truth = pd.read_csv(paths["truth"])
    assert {"coef_pre_Si", "coef_retained_Si", "background_parameters", "offset_keV", "a", "b"} <= set(truth.columns)
    assert json.loads(paths["metadata"].read_text())["response_order"] == [
        "broaden", "low_energy_tail", "si_escape", "recalibrate"]
    assert json.loads(truth.loc[0, "background_parameters"])["family"] == "smooth"
    with pytest.raises(FileExistsError):
        generator.generate_perturbed(3, 19, RAW, tmp_path, **simple_dictionary)
    after = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    assert before == after


def test_cli_perturb_works_from_another_directory(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / "src/synthetic-gen.py"), "--perturb",
        "--n", "2", "--seed", "901001", "--standards-dir", str(RAW),
        "--output-dir", str(tmp_path / "output"), "--offset-kev-range", "0", "0",
        "--sigma64-kev-range", "0", "0"], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "output/synthetic_perturbed_spectra.csv").is_file()
    assert (tmp_path / "output/synthetic_perturbed_truth.csv").is_file()


@pytest.mark.parametrize("ranges", [
    {"offset_keV": (0.02, -0.02)}, {"sigma64_keV": -0.1},
    {"escape_frac": 1.01}, {"background_width_keV": 0}, {"imagined_parameter": 1}])
def test_invalid_ranges_fail(generator, simple_dictionary, ranges):
    with pytest.raises(ValueError):
        generator.make_perturbed(1, 1, **simple_dictionary, ranges=ranges)


def test_nan_probabilities_are_rejected(generator, simple_dictionary):
    with pytest.raises(ValueError):
        generator.make_perturbed(1, 1, **simple_dictionary, control="null", blank_fraction=np.nan)
