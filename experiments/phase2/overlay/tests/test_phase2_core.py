"""Native/observed shape, count aggregation and configuration regressions."""
from pathlib import Path
import importlib.util
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('phase2_core_tests',ROOT/'src/poisson_decomp_phase2_core.py')
S=importlib.util.module_from_spec(spec);sys.modules[spec.name]=S;spec.loader.exec_module(S)


@pytest.fixture
def native_dictionary(tmp_path):
    source=np.arange(1201)*.01-.5
    centers=[6.,1.49,5.,10.8]
    widths=[.035,.045,.04,.035]
    templates=np.array([np.exp(-.5*((source-c)/w)**2) for c,w in zip(centers,widths)])
    templates/=templates.sum(1,keepdims=True)
    frame=pd.DataFrame(templates,columns=[f'{v:.4f}' for v in source])
    frame.insert(0,'element',['Ga','Ga','Zn','Y'])
    frame.insert(0,'atom',['Ga_K','Ga_L','Zn_K','Y_K'])
    path=tmp_path/'native_dictionary.csv';frame.to_csv(path,index=False)
    return path,source,templates


def test_native_basis_keeps_complete_source_and_screens_observed_area(native_dictionary):
    path,source,templates=native_dictionary;observed=np.arange(601)*.01+1.5
    q=S._basis(str(path),path.stat().st_mtime_ns,tuple(observed),6,(),.05)
    assert q.d.shape == (3,len(source))
    assert q.identity_observed.shape == (3,len(observed))
    np.testing.assert_allclose(q.d.sum(1),1,atol=1e-14)
    assert .05 < q.identity_observed[1].sum() < .6
    assert q.atom_names == ['Ga_K','Ga_L','Zn_K']
    assert q.elements == ['Ga','Zn']
    assert q.excluded[0]['atom']=='Y_K'
    assert q.excluded[0]['retained_fraction'] < .05


def test_noiseless_native_counts_recover_at_element_level(native_dictionary):
    path,source,templates=native_dictionary;observed=np.arange(601)*.01+1.5
    amps=np.array([12000.,6000.,9000.])
    signal=S._forward().resample(amps@templates[:3],source,observed)
    out=S.decompose(signal[None,:],observed,{'dictionary_path':str(path),'fit_nuisance':False,
        'workers':1,'background_knots':6,'cluster_elimination':False,
        'detection_threshold':0.,'max_iter':800,'return_fitted':True,
        'source_probability_tolerance':None})
    retained=S._forward().resample(templates[:3],source,observed).sum(1)
    expected=np.array([amps[:2]@retained[:2],amps[2]*retained[2]])
    assert out['elements'] == ['Ga','Zn']
    np.testing.assert_allclose(out['coef'][0],expected,rtol=1e-3)
    np.testing.assert_allclose(out['fitted_counts'][0],signal,rtol=1e-4,atol=1e-5)
    assert out['fitted_counts'].shape == (1,len(observed))
    assert out['metadata']['source_grid_bins']==len(source)
    assert out['metadata']['observed_grid_bins']==len(observed)
    assert out['metadata']['source_grid_cropped'] is False
    assert out['nuisance'][0]['window_lost_counts'] > 1000
    assert out['nuisance'][0]['response_incremental_lost_counts']==pytest.approx(0,abs=1e-7)


def test_series_covariance_cross_terms_are_propagated():
    q=S._Basis();q.k=2;q.nb=0;q.b=np.empty((0,4));q.elements=['Ga'];q.group=np.array([0,0])
    transformed=np.array([[.6,.2,.1,.1],[.1,.1,.2,.6]])
    amplitudes=np.array([1000.,2000.]);mean=amplitudes@transformed
    information=(transformed/mean)@transformed.T
    covariance=np.linalg.inv(information)
    expected_variance=np.ones(2)@covariance@np.ones(2)
    # The off-diagonal correction matters for these overlapping templates.
    assert abs(expected_variance-np.trace(covariance)) > 1000
    coef,se,*_=S._fisher(mean,q,amplitudes,np.zeros(6),transformed,False)
    assert coef[0]==pytest.approx(3000)
    assert se[0]**2==pytest.approx(expected_variance,rel=1e-10)


def test_jax_objective_and_information_shapes_use_both_grids(native_dictionary):
    pytest.importorskip('jax')
    path,source,templates=native_dictionary;observed=np.arange(601)*.01+1.5
    q=S._basis(str(path),path.stat().st_mtime_ns,tuple(observed),6,(),.05)
    theta=np.array([.26,.1,.18,.45,.2,.2])
    a=np.r_[[.4,.2,.3],np.full(q.nb,.1/q.nb)]
    transformed=S._response(q,q.d,theta)
    y=a[:q.k]@transformed+a[q.k:]@q.b
    objective=S._make_objective(q)
    value,gradient=objective(np.r_[a,theta],y)
    expected=np.sum(y-y*np.log(np.maximum(y,1e-15)))
    assert float(value)==pytest.approx(expected,abs=1e-10)
    assert np.isfinite(np.asarray(gradient)).all()
    mean_jac,survival_jac=S._make_information_derivatives(q)
    assert np.asarray(mean_jac(theta,a[:q.k]@q.d)).shape==(len(observed),6)
    retention_jac=np.asarray(survival_jac(theta))
    assert retention_jac.shape==(len(source),6)
    assert (q.d@retention_jac).shape==(q.k,6)


def test_json_yaml_solver_mapping_and_relative_paths(tmp_path):
    import yaml
    payload={'schema_version':'dataset-v1','dataset':'test fixture',
             'solver':{'dictionary_path':'data/txrf-bruker-standards/txrf_std_dict_v2.csv',
                       'calibration_path':'configs/test_candidate.json','workers':1}}
    yaml_path=tmp_path/'dataset.yaml';yaml_path.write_text(yaml.safe_dump(payload))
    json_path=tmp_path/'dataset.json';json_path.write_text(json.dumps(payload))
    for p in [yaml_path,json_path]:
        cfg=S.load_configuration(p)
        assert cfg['dictionary_path']==str(ROOT/'data/txrf-bruker-standards/txrf_std_dict_v2.csv')
        assert cfg['calibration_path']==str(ROOT/'configs/test_candidate.json')
        assert cfg['workers']==1
        assert 'dataset' not in cfg
    yaml_path.write_text('solver:\n  unknown_metadata: true\n')
    with pytest.raises(ValueError,match='unknown configuration keys'):
        S.load_configuration(yaml_path)
    yaml_path.write_text('solver: null\n')
    with pytest.raises(ValueError,match='solver configuration must be a mapping'):
        S.load_configuration(yaml_path)
    with pytest.raises(ValueError,match='calibration_path must be a nonempty path'):
        S._effective_config({'calibration_path':''})


def test_strict_certificate_binds_core_and_both_forward_modules(native_dictionary,tmp_path):
    """Synthetic byte-guard fixture only; this is not calibration evidence."""
    path,source,templates=native_dictionary;observed=np.arange(601)*.01+1.5
    certificate=tmp_path/'unit_test_certificate.json'
    cfg={'dictionary_path':str(path),'fit_nuisance':False,'workers':1,
         'background_knots':6,'cluster_elimination':False,'calibration_path':str(certificate)}
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    content={'dictionary_sha256':sha(path),'core_sha256':sha(S.__file__),
        'solver_sha256':'a'*64, # Public entry bytes are not numerical core bytes.
        'forward_sha256':sha(ROOT/'src/forward_model_phase2.py'),
        'base_forward_sha256':sha(ROOT/'src/forward_model.py'),
        'config_sha256':S.configuration_fingerprint(cfg)[1],
        'status':'validated_clean_null','thresholds':{'Ga':5.,'Zn':5.}}
    certificate.write_text(json.dumps(content))
    out=S.decompose(np.zeros((1,len(observed))),observed,cfg)
    assert not out['present'].any()
    content['base_forward_sha256']='0'*64;certificate.write_text(json.dumps(content))
    with pytest.raises(ValueError,match='base_forward_sha256'):
        S.decompose(np.zeros((1,len(observed))),observed,cfg)
    content['base_forward_sha256']=sha(ROOT/'src/forward_model.py')
    content['core_sha256']='0'*64;certificate.write_text(json.dumps(content))
    with pytest.raises(ValueError,match='core_sha256'):
        S.decompose(np.zeros((1,len(observed))),observed,cfg)


def test_optional_support_preserves_full_normalisation_screen_and_fingerprint(tmp_path):
    source=np.arange(4096)*.01-.9584
    observed=np.arange(1596)*.01-.96
    templates=[]
    for center in [6.4,8.05]:
        peak=np.exp(-.5*((source-center)/.04)**2);peak/=peak.sum()
        templates.append(.95*peak+.05/len(source))
    templates=np.array(templates)
    frame=pd.DataFrame(templates,columns=[f'{v:.4f}' for v in source])
    frame.insert(0,'element',['Fe','Cu']);frame.insert(0,'atom',['Fe_K','Cu_K'])
    path=tmp_path/'full_native_numeric_fixture.csv';frame.to_csv(path,index=False)
    args=(str(path),path.stat().st_mtime_ns,tuple(observed),6,(),.05)
    full=S._basis(*args,None);bounded=S._basis(*args,1e-12)
    assert len(full.source_e)==4096
    assert len(bounded.source_e)<2200
    assert len(bounded.full_source_e)==4096
    np.testing.assert_array_equal(full.identity_observed,bounded.identity_observed)
    assert bounded.elements==full.elements
    np.testing.assert_allclose(full.d.sum(1),1,atol=1e-14)
    assert np.all(bounded.d.sum(1)<.99)
    assert np.all(bounded.source_discarded_mass>.01)
    np.testing.assert_allclose(bounded.d.sum(1)+bounded.source_discarded_mass,1,atol=1e-14)
    theta=np.array([.2,-.3,.3,.7,.4,.5])
    a=np.array([12000.,8000.])
    mean_full=S._response(full,a@full.d,theta)
    mean_bounded=S._response(bounded,a@bounded.d,theta)
    limit=a.sum()*bounded.source_support['mathematical_output_L1_bound_per_input_photon']
    assert np.abs(mean_full-mean_bounded).sum() <= limit+1e-8
    assert S.configuration_fingerprint({'source_probability_tolerance':None})[1] != S.configuration_fingerprint({'source_probability_tolerance':1e-12})[1]
