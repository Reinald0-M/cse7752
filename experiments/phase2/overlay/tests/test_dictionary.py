"""Physical series provenance, native coordinates, visibility and write safety."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/txrf-bruker-standards/raw"


@pytest.fixture(scope="module")
def builder():
    spec = importlib.util.spec_from_file_location("series_builder_test", ROOT / "src/build_dictionary.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _raw(path, energy, counts):
    np.savetxt(path, np.column_stack([energy, counts]), header="energy counts", comments="",
               fmt=["%.4f", "%.12g"])


@pytest.fixture
def small_raw(tmp_path):
    folder = tmp_path / "raw"
    folder.mkdir()
    energy = np.arange(1001) * 0.01
    for name, center in [("Si_K", 174), ("Fe_K", 640), ("Cl_K", 262), ("Rh_L", 263), ("Ru_L", 261)]:
        counts = np.zeros(len(energy)); counts[center] = 100
        _raw(folder / (name + ".txt"), energy, counts)
    counts = np.zeros(len(energy)); counts[300] = 100; counts[2] = -2
    _raw(folder / "Ag_L.txt", energy + 0.0025, counts)
    return folder


def test_series_rows_and_reference_only_negative_processing_are_auditable(builder, small_raw, tmp_path):
    before = {p.name: p.read_bytes() for p in small_raw.glob("*.txt")}
    result = builder.build_dictionary(small_raw, tmp_path / "dict.csv", tmp_path / "provenance.json",
                                      target_grid_csvs=[])
    frame = pd.read_csv(result["output_csv"])
    provenance = json.loads(Path(result["provenance_json"]).read_text())
    assert set(frame.atom) == {"Si_K", "Fe_K", "Cl_K", "Ag_L"}
    assert set(zip(frame.atom, frame.element)) == {("Si_K", "Si"), ("Fe_K", "Fe"), ("Cl_K", "Cl"), ("Ag_L", "Ag")}
    assert provenance["n_source_files"] == 6
    assert {row["atom"] for row in provenance["physical_exclusions"]} == {"Rh_L", "Ru_L"}
    ag = next(row for row in provenance["sources"] if row["atom"] == "Ag_L")
    assert ag["negative_bins_clipped"] == 1
    assert ag["negative_ordinate_area_removed"] == 2
    assert ag["source_total_nonnegative"] == 100
    columns = [col for col in frame if col.replace(".", "", 1).isdigit()]
    np.testing.assert_allclose(frame[columns].sum(axis=1), 1, rtol=0, atol=1e-12)
    assert np.all(frame[columns].to_numpy() >= 0)
    assert before == {p.name: p.read_bytes() for p in small_raw.glob("*.txt")}
    assert result["output_csv_sha256"] == hashlib.sha256(Path(result["output_csv"]).read_bytes()).hexdigest()


def test_ag_native_phase_preserves_the_independently_known_single_photon_centroid(builder, small_raw, tmp_path):
    result = builder.build_dictionary(small_raw, tmp_path / "dict.csv", tmp_path / "provenance.json",
                                      target_grid_csvs=[])
    frame = pd.read_csv(result["output_csv"])
    energy = builder.energy_from_csv(result["output_csv"])
    columns = [f"{value:.4f}" for value in energy]
    ag = frame.loc[frame.atom == "Ag_L", columns].to_numpy(float)[0]
    # The input is a single 100-photon source bin centred at 3.0025 keV.
    assert abs(float(ag @ energy / ag.sum()) - 3.0025) < 1e-12
    assert ag[np.argmin(abs(energy - 3.0))] == pytest.approx(0.75, abs=1e-12)
    assert ag[np.argmin(abs(energy - 3.01))] == pytest.approx(0.25, abs=1e-12)


def test_real_measured_series_and_target_visibility_match_physical_coverage(builder, tmp_path):
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in RAW.glob("*.txt")}
    result = builder.build_dictionary(RAW, tmp_path / "dict.csv", tmp_path / "provenance.json",
                                      target_grid_csvs=[ROOT / "data/txrf-real-world/test_raw.csv"])
    frame = pd.read_csv(result["output_csv"])
    provenance = json.loads(Path(result["provenance_json"]).read_text())
    assert result["n_atoms"] == 89
    assert result["n_elements"] == 68
    assert frame.atom.is_unique
    assert (frame.atom == "Pb_L").sum() == 1 and (frame.atom == "Pb_M").sum() == 1
    assert provenance["canonical_grid"]["n_bins"] == 4096
    assert provenance["canonical_grid"]["first_center_keV"] == pytest.approx(-0.9584)
    assert provenance["canonical_grid"]["last_center_keV"] == pytest.approx(39.9916)
    visibility = provenance["target_visibility"][0]
    excluded = {r["atom"] for r in visibility["atoms"] if r["excluded_for_grid"]}
    assert excluded == {"As_L", "Mg_K", "Mo_K", "Y_K"}
    assert visibility["n_visible_atoms"] == 85
    assert len(visibility["visible_elements"]) == 67
    assert {"As", "Mo", "Y"} <= set(visibility["visible_elements"])
    assert "Mg" not in visibility["visible_elements"]
    ag = next(r for r in provenance["sources"] if r["atom"] == "Ag_L")
    assert ag["native_grid"]["first_center_keV"] == pytest.approx(-0.9559)
    assert ag["canonical_lost_fraction"] < 1e-12
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in RAW.glob("*.txt")}


def test_visibility_rule_keeps_an_atom_with_exactly_five_percent_area(builder, small_raw, tmp_path):
    energy = np.arange(1001) * 0.01
    counts = np.zeros(len(energy)); counts[175] = 5; counts[300] = 95
    _raw(small_raw / "P_K.txt", energy, counts)
    target = tmp_path / "window.csv"
    pd.DataFrame(columns=[f"{value:.4f}" for value in np.arange(1.70, 1.801, 0.01)]).to_csv(target, index=False)
    result = builder.build_dictionary(small_raw, tmp_path / "dict.csv", tmp_path / "p.json",
                                      target_grid_csvs=[target])
    provenance = json.loads(Path(result["provenance_json"]).read_text())
    atom = next(row for row in provenance["target_visibility"][0]["atoms"] if row["atom"] == "P_K")
    assert atom["retained_fraction"] == 0.05
    assert atom["excluded_for_grid"] is False


@pytest.mark.parametrize("existing", ["dict.csv", "provenance.json"])
def test_builder_preflights_both_outputs_and_never_overwrites(builder, small_raw, tmp_path, existing):
    sentinel = tmp_path / existing; sentinel.write_bytes(b"retain existing result")
    with pytest.raises(FileExistsError):
        builder.build_dictionary(small_raw, tmp_path / "dict.csv", tmp_path / "provenance.json",
                                 target_grid_csvs=[])
    assert sentinel.read_bytes() == b"retain existing result"
    other = tmp_path / ("provenance.json" if existing == "dict.csv" else "dict.csv")
    assert not other.exists()


def test_arbitrary_physical_exclusions_need_a_reason(builder, small_raw, tmp_path):
    with pytest.raises(ValueError, match="physical exclusion"):
        builder.build_dictionary(small_raw, tmp_path / "dict.csv", tmp_path / "p.json",
                                 target_grid_csvs=[], excluded_series=["Fe_K"])


def test_invalid_native_grid_is_rejected_without_products(builder, small_raw, tmp_path):
    path = small_raw / "Fe_K.txt"
    _raw(path, np.array([0., 1., 1.1]), np.array([1., 2., 3.]))
    with pytest.raises(ValueError, match="uniform"):
        builder.build_dictionary(small_raw, tmp_path / "dict.csv", tmp_path / "p.json", target_grid_csvs=[])
    assert not (tmp_path / "dict.csv").exists()


def test_dataset_yaml_keeps_all_physically_observable_candidates():
    paths = sorted((ROOT / "configs/datasets").glob("*.yaml"))
    assert {p.stem for p in paths} >= {"txrf_real", "inks_exp1_full", "inks_exp2_full"}
    for path in paths:
        spec = yaml.safe_load(path.read_text())
        assert spec["schema_version"] == 1
        assert spec["solver"]["elements"] is None
        assert spec["solver"]["min_observable_area"] == 0.05
        assert spec["solver"]["dictionary_path"].endswith("txrf_std_dict_v2.csv")
        assert "dataset" not in spec["solver"]
