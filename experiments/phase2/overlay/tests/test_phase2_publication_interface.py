"""Pure publication-binding checks, not empirical calibration evidence."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def publisher():
    spec = importlib.util.spec_from_file_location("phase2_publication_test", ROOT/"tools/publish_phase2_profile.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_only_two_literal_values_change(publisher):
    source = (b'# Preserve every unrelated byte.\n'
        b'_EMPIRICAL_CONFIG_SHA256 = "PHASE2_PROFILE_NOT_YET_PUBLISHED"\n'
        b'_FROZEN_SPEC_SHA256 = "PHASE2_THRESHOLDS_NOT_YET_FROZEN"\n'
        b'def decompose(value):\n    return value + 1\n')
    # These hashes are labelled binding fixtures, not measured model identities.
    first, second = "1"*64, "2"*64
    updated, proof = publisher.patch_publication_literals(source, first, second)
    expected = source.replace(b'"PHASE2_PROFILE_NOT_YET_PUBLISHED"', ('"'+first+'"').encode())
    expected = expected.replace(b'"PHASE2_THRESHOLDS_NOT_YET_FROZEN"', ('"'+second+'"').encode())
    assert updated==expected
    assert proof["all_other_entry_logic_unchanged"] is True
    assert set(proof["changed_constants"])==publisher.PUBLICATION_CONSTANTS


def test_existing_bindings_cannot_be_republished(publisher):
    source = (b'_EMPIRICAL_CONFIG_SHA256 = "already-published"\n'
              b'_FROZEN_SPEC_SHA256 = "PHASE2_THRESHOLDS_NOT_YET_FROZEN"\n')
    with pytest.raises(ValueError, match="unpublished placeholder"):
        publisher.patch_publication_literals(source, "1"*64, "2"*64)


def test_missing_binding_is_rejected(publisher):
    with pytest.raises(ValueError, match="Missing or duplicate"):
        publisher.patch_publication_literals(b'_EMPIRICAL_CONFIG_SHA256 = "PHASE2_PROFILE_NOT_YET_PUBLISHED"\n',
                                             "1"*64, "2"*64)


def test_protocol_timestamps_require_timezone(publisher):
    with pytest.raises(ValueError, match="timezone"):
        publisher._timestamp("2026-01-01T00:00:00")
    assert publisher._timestamp("2026-01-01T00:00:00+00:00") < publisher._timestamp("2026-01-01T00:00:01+00:00")
