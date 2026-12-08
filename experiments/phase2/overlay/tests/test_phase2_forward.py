"""Independent native-grid geometry, response and adjoint checks."""
from pathlib import Path
import importlib.util
import hashlib
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("phase2_forward_tests", ROOT/"src/forward_model_phase2.py")
F = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = F
spec.loader.exec_module(F)


def test_frozen_phase1_forward_and_core_bytes():
    assert hashlib.sha256((ROOT/"src/forward_model.py").read_bytes()).hexdigest() == "e2fe023ea8c62fb926a671bbde3d0de324578051b4431f7decf0704dde886cd8"
    assert hashlib.sha256((ROOT/"src/poisson_decomp_core.py").read_bytes()).hexdigest() == "cc99c147157fed2dd1771c30290fb66922d2ce48991bc0c96e6c72c2d40f060c"


def test_fused_affine_observation_against_interval_overlap():
    source=np.arange(7,dtype=float)+.5
    observed=np.arange(14)*.5+.25
    counts=np.array([1.,2.,3.,4.,5.,6.,7.])
    offset,gain=.2,.1
    # Independent overlap integral: each original bin's photons are uniform
    # over its affinely transformed interval, whose width is 1+gain.
    slo=np.arange(7)*(1+gain)+offset
    shi=(np.arange(7)+1)*(1+gain)+offset
    dlo=np.arange(14)*.5;dhi=dlo+.5
    overlap=np.maximum(0,np.minimum(shi[:,None],dhi)-np.maximum(slo[:,None],dlo))
    expected=counts@(overlap/(1+gain))
    batch=np.stack([counts,2*counts]).reshape(1,2,-1)
    out,info=F.apply_response_to_grid(batch,source,observed,offset,gain,return_info=True)
    assert out.shape == (1,2,14)
    np.testing.assert_allclose(out[0,0],expected,atol=1e-13)
    np.testing.assert_allclose(out[0,1],2*expected,atol=1e-13)
    np.testing.assert_allclose(info['lost_counts'],batch.sum(-1)-out.sum(-1))


def test_outside_window_photons_can_enter_by_affine_and_escape():
    source=np.arange(401)*.01
    observed=np.arange(101)*.01+1.5
    u=np.zeros(len(source));u[148]=100
    old=F._base_forward()
    assert old.resample(u,source,observed).sum() == pytest.approx(0)
    transformed=F.apply_response_to_grid(u,source,observed,offset_keV=.03)
    assert transformed.sum() == pytest.approx(100)
    assert observed[np.argmax(transformed)] == pytest.approx(1.51)
    # Premature cropping would have irreversibly discarded this source.
    assert old.apply_response(old.resample(u,source,observed),observed,offset_keV=.03).sum() == pytest.approx(0)
    observed=np.arange(81)*.01+.7
    u[:]=0;u[250]=100
    out=F.apply_response_to_grid(u,source,observed,escape_frac=.05)
    assert out.sum() == pytest.approx(5)
    assert observed[np.argmax(out)] == pytest.approx(.76)


def test_outside_window_tail_and_gaussian_match_analytic_kernel_mass():
    source=np.arange(401)*.01
    observed=np.arange(41)*.01+1.4
    u=np.zeros(len(source));u[200]=100
    fraction,tau=.2,.06;q=np.exp(-.01/tau)
    expected=100*fraction*(1-q)*np.sum(q**np.arange(20,61))
    actual=F.apply_response_to_grid(u,source,observed,tail_frac=fraction,tau_keV=tau)
    assert actual.sum() == pytest.approx(expected,rel=1e-12)
    observed=np.arange(101)*.01+1.5
    u[:]=0;u[148]=100;sigma=.02
    offsets=np.arange(-16,17)
    weights=np.exp(-.5*(offsets*.01/sigma)**2)
    expected=100*weights[offsets>=2].sum()/weights.sum()
    actual=F.apply_response_to_grid(u,source,observed,a=sigma**2)
    assert actual.sum() == pytest.approx(expected,rel=1e-11)


def test_same_grid_response_preserves_phase1_numerical_behavior():
    e=np.arange(601)*.01
    u=np.exp(-.5*((e-3.1)/.055)**2)*100
    p=dict(offset_keV=.013,gain=.001,a=.0002,b=.00002,escape_frac=.02,tail_frac=.03)
    old=F._base_forward().apply_response(u,e,**p)
    np.testing.assert_array_equal(F.apply_response_to_grid(u,e,e,**p),old)


def test_jax_native_response_adjoint_and_seven_parameter_gradients():
    jax=pytest.importorskip('jax');jax.config.update('jax_enable_x64',True)
    import jax.numpy as jnp
    source=np.arange(901)*.01
    observed=np.arange(301)*.01+2.005
    rng=np.random.default_rng(809193)
    templates=rng.gamma(1.4,1,size=(4,len(source)))
    templates/=templates.sum(1,keepdims=True)
    p=np.array([.013,-.0013,.0002,.00002,.025,.04,.067])
    response=F.make_jax_response_to_grid(source,observed)
    compiled=jax.jit(lambda u,p:response(u,*p))
    batch=templates.reshape(1,4,-1)
    actual=np.asarray(compiled(batch,jnp.asarray(p)))
    expected=F.apply_response_to_grid(batch,source,observed,*p)
    assert actual.shape == (1,4,len(observed))
    np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-12)
    survival=F.make_jax_survival_to_grid(source,observed)
    retained=np.asarray(jax.jit(lambda p:survival(*p))(p))
    assert retained.shape == source.shape
    assert retained.min() >= -1e-12 and retained.max() <= 1+1e-12
    np.testing.assert_allclose(templates@retained,expected.sum(-1).ravel(),atol=1e-12)
    derivative=np.asarray(jax.jit(jax.jacfwd(lambda p:survival(*p)))(p))
    assert derivative.shape == (len(source),7)
    assert np.isfinite(derivative).all()
    steps=[1e-7,1e-8,1e-8,1e-9,1e-7,1e-7,1e-7]
    numerical=[]
    for i,h in enumerate(steps):
        plus=p.copy();minus=p.copy();plus[i]+=h;minus[i]-=h
        numerical.append((F.apply_response_to_grid(templates,source,observed,*plus).sum(-1)
                         -F.apply_response_to_grid(templates,source,observed,*minus).sum(-1))/(2*h))
    np.testing.assert_allclose(templates@derivative,np.asarray(numerical).T,rtol=5e-5,atol=2e-7)


def test_full4096_source_counts_and_numpy_jax_agree():
    jax=pytest.importorskip('jax');jax.config.update('jax_enable_x64',True)
    source=np.arange(4096)*.01-.9584
    observed=np.arange(1300)*.01+1.5016
    u=np.zeros(len(source));u[1550]=100;u[736]=1000
    p=dict(a=.0002,b=.00002,escape_frac=.02,tail_frac=.03,offset_keV=.013,gain=.001)
    response=F.make_jax_response_to_grid(source,observed)
    actual=np.asarray(jax.jit(lambda row:response(row,**p))(u))
    expected,info=F.apply_response_to_grid(u,source,observed,return_info=True,**p)
    assert actual.shape == observed.shape
    np.testing.assert_allclose(actual,expected,atol=2e-10,rtol=1e-9)
    assert info['lost_counts'] == pytest.approx(u.sum()-actual.sum(),abs=1e-8)


def test_optional_support_bounds_and_error_budget():
    source=np.arange(4096)*.01-.9584
    observed=np.arange(1596)*.01-.96
    whole,full=F.bounded_source_support(source,observed,None)
    assert (whole.start,whole.stop)==(0,len(source))
    assert full['mathematical_output_L1_bound_per_input_photon']==0
    selected,record=F.bounded_source_support(source,observed,1e-12)
    assert selected.start==0
    assert 2000 < selected.stop < 2150
    assert record['mathematical_output_L1_bound_per_input_photon'] <= 1e-12
    assert record['gaussian_normalization_L1_bound'] < .5e-12
    assert record['floating_point_roundoff_included'] is False
    edges=F.bin_edges(source)
    wanted=record['desired_source_edge_range_keV']
    assert edges[selected.stop] >= wanted[1]
    # Real-data grid also has a safely padded lower computational boundary.
    real=np.arange(1300)*.01+1.5016
    selected,record=F.bounded_source_support(source,real,1e-12)
    assert 0 < selected.start < 200 and selected.stop < 2100
    assert edges[selected.start] <= record['desired_source_edge_range_keV'][0]
    for invalid in [0,-1e-12,np.nan,np.inf,.1]:
        with pytest.raises(ValueError,match='source_probability_tolerance'):
            F.bounded_source_support(source,observed,invalid)
    with pytest.raises(ValueError,match='Gaussian-support normalisation budget'):
        F.bounded_source_support(source,observed,1e-15)


def test_full_bounded_operators_at_physical_bounds_and_crop_boundaries():
    source=np.arange(4096)*.01-.9584
    observed=np.arange(1300)*.01+1.5016
    selected,record=F.bounded_source_support(source,observed,1e-12)
    inverse=record['affine_inverse_observed_edge_union_keV']
    indices={0,len(source)-1,selected.start-1,selected.start,selected.start+1,
             selected.stop-1,selected.stop,selected.stop+1}
    indices.update(np.searchsorted(source,[inverse[0],inverse[1],1.5016,14.4916]).tolist())
    indices=sorted(i for i in indices if 0<=i<len(source))
    photons=np.zeros((len(indices),len(source)))
    photons[np.arange(len(indices)),indices]=1.
    allowed=record['mathematical_output_L1_bound_per_input_photon']
    worst=0.
    for a,b in [(0.,0.),(.06**2,0.),(0.,.06**2/6.4),(.5*.06**2,.5*.06**2/6.4)]:
        for offset in [-.05,.05]:
            for gain in [-.01,.01]:
                for escape,tail in [(0.,0.),(.05,.1)]:
                    p=dict(offset_keV=offset,gain=gain,a=a,b=b,
                           escape_frac=escape,tail_frac=tail,tau_keV=.06)
                    full=F.apply_response_to_grid(photons,source,observed,**p)
                    bounded=F.apply_response_to_grid(photons[:,selected],source[selected],observed,**p)
                    error=np.abs(full-bounded).sum(1).max()
                    worst=max(worst,float(error))
    # This numerical check allows a separate float64 roundoff allowance;
    # the exact-arithmetic metadata bound does not claim to include it.
    assert worst <= allowed+2e-13


def test_full_bounded_operators_on_independent_dense_mixtures_without_renormalising():
    source=np.arange(4096)*.01-.9584
    observed=np.arange(1596)*.01-.96
    selected,record=F.bounded_source_support(source,observed,1e-12)
    rng=np.random.default_rng(61890198)
    counts=rng.gamma(1.2,1,size=(3,len(source)))
    counts/=counts.sum(1,keepdims=True)
    retained_source=counts[:,selected]
    assert np.all(retained_source.sum(1)<.6)
    p=dict(offset_keV=-.035,gain=.007,a=.0003,b=.0001,
           escape_frac=.035,tail_frac=.08,tau_keV=.06)
    full=F.apply_response_to_grid(counts,source,observed,**p)
    bounded=F.apply_response_to_grid(retained_source,source[selected],observed,**p)
    assert np.max(np.abs(full-bounded).sum(1)) <= record['mathematical_output_L1_bound_per_input_photon']+2e-13
