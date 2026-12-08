"""Recording identity/metadata interfaces only; no statistical evidence."""
from pathlib import Path
from types import SimpleNamespace
from importlib import util
import hashlib
import pytest

ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
    s=util.spec_from_file_location(name,ROOT/path)
    m=util.module_from_spec(s);s.loader.exec_module(m);return m

def test_experimental_profile_is_recorded_without_empirical_attribute(tmp_path):
    m=load('experimental_recorder_metadata','tools/evaluate_real.py')
    src=tmp_path/'src';src.mkdir()
    for name in ['poisson_decomp.py','forward_model.py','core.py','response.py']:
        (src/name).write_text('# mock interface bytes\n')
    dictionary=tmp_path/'dictionary.csv';dictionary.write_text('mock bytes\n')
    profile=tmp_path/'experimental.json';profile.write_text('{"fixture":"metadata only"}\n')
    solver=SimpleNamespace(_CORE_PATH=src/'core.py',
        _CORE=SimpleNamespace(_forward=lambda:SimpleNamespace(__file__=str(src/'response.py'))),
        _EXPERIMENTAL_CONFIG_PATH=profile)
    state=m.source_state(tmp_path,{'dictionary_path':str(dictionary),'detection_threshold':None},solver)
    assert state['experimental_profile']['sha256']==hashlib.sha256(profile.read_bytes()).hexdigest()
    assert 'empirical_profile' not in state

def test_preserved_recording_source_is_used_only_with_exact_bytes(tmp_path):
    m=load('recording_identity_fallback','tools/apply_experimental_thresholds_to_real.py')
    folder=tmp_path/'tools';folder.mkdir()
    current=folder/'evaluate_real.py';current.write_bytes(b'# new metadata only\n')
    original=folder/'evaluate_real_calibration.py';original.write_bytes(b'# original recording source\n')
    expected=hashlib.sha256(original.read_bytes()).hexdigest()
    assert m._recording_evaluator(tmp_path,expected)==original
    original.write_bytes(b'# tampered source\n')
    with pytest.raises(ValueError,match='no exact preserved source'):
        m._recording_evaluator(tmp_path,expected)
