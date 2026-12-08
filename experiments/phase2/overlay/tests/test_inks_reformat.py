"""Additive full-range export preserves the old path and measured count units."""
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
REF = ROOT / "data/txrf-real-world/test_raw.csv"
WORKBOOK = ROOT / "data/xrf-inks/Raw data-ancient inks_16Ene2021.xlsx"


@pytest.fixture(scope="module")
def inks():
    spec = importlib.util.spec_from_file_location("extended_inks_test", ROOT / "src/xrf-inks-reformat.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def native_fixture():
    meta = pd.DataFrame({"sample": ["r1", "r2", "r3", "check"],
                         "point_code": ["a", "b", "c", "instrument"],
                         "group": ["G1", "G2", "G3", "G1"],
                         "material": ["ink"] * 4,
                         "exposure": [1, 2, 3, 1], "filter_position": [3, 1, 5, 1],
                         "tube_kV": [40., 40., 14.975, 40.],
                         "timestamp": pd.date_range("2021-01-01", periods=4, freq="min"),
                         "offset_keV": [0., 0.005, -0.004, 0.], "slope_keV": [0.02] * 4})
    counts = np.zeros((4, 2048)); counts[:, 99] = [10., 20., 30., 40.]
    return meta, counts


def test_full_export_keeps_native_centroids_and_never_writes_legacy_products(inks, native_fixture, tmp_path):
    meta, counts = native_fixture
    old_paths = [tmp_path / name for name in ["xrf_inks_spectra.csv", "xrf_inks_exp1_raw.csv",
                                             "xrf_inks_key.csv", "xrf_inks_ppm.csv"]]
    for path in old_paths: path.write_bytes(b"keep legacy bytes")
    written, provenance = inks.write_extended_txrf_style(meta, counts, REF, tmp_path, 25.)
    assert all(p.read_bytes() == b"keep legacy bytes" for p in old_paths)
    assert len(written) == 3
    assert provenance["legacy_products_written"] is False
    assert provenance["n_native_spectra"] == 4
    assert provenance["n_selected_spectra"] == 3
    assert provenance["n_excluded_instrument_check_spectra"] == 1
    assert provenance["output_grid"]["n_bins"] == 2350
    assert provenance["output_grid"]["last_center_keV"] <= 25
    means = []
    for i, (path, frame) in enumerate(written.items()):
        energy = np.asarray(frame.columns[3:], float)
        values = frame.iloc[0, 3:].to_numpy(float)
        assert values.sum() == pytest.approx([10., 20., 30.][i], abs=1e-12)
        means.append(float(values @ energy / values.sum()))
        assert path.name.endswith("_full_raw.csv")
        assert np.any(abs(energy - 20.2161) < 0.01)
        assert np.any(abs(energy - 22.7237) < 0.01)
    np.testing.assert_allclose(means, [2., 2.005, 1.996], rtol=0, atol=1e-10)
    assert json.loads((tmp_path / "xrf_inks_full_provenance.json").read_text())["requested_emax_keV"] == 25


def test_full_export_preflights_every_target_before_writing(inks, native_fixture, tmp_path):
    meta, counts = native_fixture
    sentinel = tmp_path / "xrf_inks_exp2_full_raw.csv"; sentinel.write_bytes(b"existing full export")
    with pytest.raises(FileExistsError):
        inks.write_extended_txrf_style(meta, counts, REF, tmp_path, 25)
    assert sentinel.read_bytes() == b"existing full export"
    assert sorted(p.name for p in tmp_path.iterdir()) == [sentinel.name]


def test_negative_observation_is_rejected_without_clipping(inks, native_fixture, tmp_path):
    meta, counts = native_fixture; counts[0, 0] = -1
    target = tmp_path / "new"
    with pytest.raises(ValueError, match="nonnegative"):
        inks.write_extended_txrf_style(meta, counts, REF, target, 25)
    assert not target.exists()
    assert counts[0, 0] == -1


@pytest.mark.parametrize("emax", [np.nan, np.inf, 1.5])
def test_invalid_maximum_is_rejected_without_products(inks, native_fixture, tmp_path, emax):
    meta, counts = native_fixture
    with pytest.raises(ValueError):
        inks.write_extended_txrf_style(meta, counts, REF, tmp_path / "new", emax)
    assert not (tmp_path / "new").exists()


def test_cli_new_branch_leaves_even_an_explicit_master_output_untouched(inks, native_fixture, tmp_path, monkeypatch):
    meta, counts = native_fixture
    workbook = tmp_path / "fixture.xlsx"; workbook.write_bytes(b"fixture source bytes")
    master = tmp_path / "legacy-master.csv"; master.write_bytes(b"existing master")
    monkeypatch.setattr(inks, "load_spectra", lambda path: (meta, counts))
    monkeypatch.setattr(inks, "load_ppm", lambda path: None)
    monkeypatch.setattr(inks, "tidy_meta", lambda value: value)
    monkeypatch.setattr(inks, "attach_ppm_info", lambda value, ppm: value)
    monkeypatch.setattr(sys, "argv", ["xrf-inks-reformat.py", "--input", str(workbook), "--output", str(master),
                                      "--txrf-ref", str(REF), "--txrf-dir", str(tmp_path / "new"), "--emax", "25"])
    inks.main()
    assert master.read_bytes() == b"existing master"
    assert not (tmp_path / "new/xrf_inks_key.csv").exists()
    assert not (tmp_path / "new/xrf_inks_ppm.csv").exists()
    assert len(list((tmp_path / "new").glob("*_full_raw.csv"))) == 3


def test_default_real_workbook_outputs_are_byte_identical_to_original(inks, tmp_path, monkeypatch):
    old_source = subprocess.check_output(["git", "show", f"{BASELINE}:src/xrf-inks-reformat.py"], cwd=ROOT, text=True)
    scope = {"__name__": "original_inks_reformat", "__file__": str(ROOT / "src/xrf-inks-reformat.py")}
    exec(compile(old_source, "git-baseline-xrf-inks-reformat.py", "exec"), scope)
    for label, main in [("baseline", scope["main"]), ("new_default", inks.main)]:
        output = tmp_path / label
        monkeypatch.setattr(sys, "argv", ["xrf-inks-reformat.py", "--input", str(WORKBOOK),
                                          "--output", str(output / "xrf_inks_spectra.csv"),
                                          "--txrf-ref", str(REF), "--txrf-dir", str(output)])
        main()
    expected = {p.name: p.read_bytes() for p in (tmp_path / "baseline").glob("*.csv")}
    actual = {p.name: p.read_bytes() for p in (tmp_path / "new_default").glob("*.csv")}
    assert len(expected) == 6
    assert actual == expected
