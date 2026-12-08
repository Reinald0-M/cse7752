"""Numerical properties against independent analytic constructions."""
from pathlib import Path
import importlib.util
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("forward_model", ROOT / "src/forward_model.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


def test_resample_overlap_and_batch():
    src = np.arange(6, dtype=float) + 0.5
    dst = np.arange(12, dtype=float) * 0.5 + 0.25
    counts = np.array([2., 4., 6., 8., 10., 12.])
    expected = np.repeat(counts / 2, 2)
    np.testing.assert_array_equal(F.resample(counts, src, dst), expected)
    batch = np.stack([counts, 3*counts]).reshape(1, 2, 6)
    out = F.resample(batch, src, dst)
    assert out.shape == (1, 2, 12)
    np.testing.assert_allclose(out[0, 1], 3*expected)


def test_affine_centroid_and_boundary_loss():
    e = np.arange(1000) * .01
    u = np.zeros(len(e));u[400] = 1234
    shifted = F.recalibrate(u, e, .017, .002)
    assert abs(shifted.sum() - u.sum()) < 1e-8
    assert abs(np.dot(e, shifted)/shifted.sum() - (e[400]*1.002+.017)) < 2e-5
    u[:] = 0;u[-1] = 100
    assert F.recalibrate(u, e, .01).sum() == pytest.approx(0, abs=1e-8)


def test_identity_preserves_all_counts_and_nonuniform_rejected():
    e = np.arange(32) * .01 - .1
    u = np.arange(32, dtype=float)
    np.testing.assert_array_equal(F.apply_response(u, e), u)
    for function in [F.resample, F.recalibrate]:
        with pytest.raises(ValueError):
            function(u, np.r_[e[:-1], e[-1]+.1], e) if function is F.resample else function(u, np.r_[e[:-1], e[-1]+.1])


def test_broadening_moment_and_edge_loss():
    e = np.arange(2001)*.001
    u = np.zeros(len(e));u[1000] = 1.0
    sigma = .025
    out = F.broaden(u, e, sigma**2, 0)
    assert abs(out.sum()-1) < 1e-12
    assert abs(np.dot(e, out)-1) < 1e-12
    assert abs(np.dot((e-1)**2, out)-sigma**2) < 1e-12
    edge = np.zeros(len(e));edge[0] = 1
    lost = F.broaden(edge, e, sigma**2, 0).sum()
    assert .50 < lost < .52


def test_fano_moment_source_energy_and_negative_grid():
    e = np.arange(2001)*.005-.1
    u = np.zeros((2,len(e)));u[0,400]=1;u[1,1200]=1
    a,b=.0001,.00006
    out = F.broaden(u,e,a,b)
    for j,index in enumerate([400,1200]):
        assert out[j].sum() == pytest.approx(1,abs=1e-12)
        assert np.dot((e-e[index])**2,out[j]) == pytest.approx(a+b*e[index],rel=1e-10)


def test_escape_subtracts_source_and_obeys_edge():
    e = np.arange(1001)*.01
    u=np.zeros(len(e));u[640]=100;u[100]=20
    out=F.si_escape(u,e,.1)
    assert out[640] == pytest.approx(90)
    assert out[466] == pytest.approx(10)
    assert out[100] == pytest.approx(20)
    assert out.sum() == pytest.approx(120)
    # An escaping photon can leave a cropped observation grid.
    sube=np.arange(151,1001)*.01
    subu=np.zeros(len(sube));subu[49]=100
    assert F.si_escape(subu,sube,.2).sum() == pytest.approx(80)


def test_tail_against_infinite_geometric_kernel():
    e=np.arange(501)*.01;u=np.zeros(len(e));u[300]=100
    fraction,tau=.2,.06;q=np.exp(-.01/tau)
    expected=np.zeros_like(u)
    expected[:301]=fraction*100*(1-q)*q**np.arange(300,-1,-1)
    expected[300]+=(1-fraction)*100
    actual=F.low_energy_tail(u,e,fraction,tau)
    np.testing.assert_allclose(actual,expected,atol=1e-13)
    edge=np.zeros_like(u);edge[0]=100
    assert F.low_energy_tail(edge,e,1,tau).sum() == pytest.approx(100*(1-q))


def test_composition_linearity_and_explicit_losses():
    e=np.arange(2001)*.005
    u=np.zeros((2,len(e)));u[0,1000]=100;u[1,1200]=70
    kwargs=dict(a=.0002,b=.00004,escape_frac=.02,tail_frac=.03,offset_keV=.012,gain=.001)
    out,info=F.apply_response(u,e,return_info=True,**kwargs)
    np.testing.assert_allclose(out.sum(0),F.apply_response(u.sum(0),e,**kwargs),atol=1e-11)
    np.testing.assert_allclose(info['retained_counts'],out.sum(-1))
    np.testing.assert_allclose(info['lost_counts'],u.sum(-1)-out.sum(-1))
    assert np.all(info['lost_counts'] >= -1e-10)
    assert np.all(info['lost_counts']/info['input_counts'] < 1e-6)


def test_jax_numpy_twins_jit_and_gradients():
    jax=pytest.importorskip('jax');jax.config.update('jax_enable_x64',True)
    import jax.numpy as jnp
    e=np.arange(601)*.01
    u=np.exp(-.5*((e-3.5)/.06)**2)*100
    p=np.array([.013,.001,.0002,.00002,.01,.02])
    response=F.make_jax_response(e)
    compiled=jax.jit(lambda row,p:response(row,p[0],p[1],p[2],p[3],p[4],p[5]))
    actual=np.asarray(compiled(jnp.asarray(u),jnp.asarray(p)))
    expected=F.apply_response(u,e,*p)
    np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-9)
    batch=np.stack([u,2*u]).reshape(1,2,-1)
    np.testing.assert_allclose(np.asarray(compiled(batch,p)),F.apply_response(batch,e,*p),rtol=1e-10,atol=1e-9)
    weights=np.sin(e*3.1)
    objective=lambda p:jnp.dot(compiled(jnp.asarray(u),p),jnp.asarray(weights))
    analytical=np.asarray(jax.grad(objective)(jnp.asarray(p)))
    steps=[1e-7,1e-7,1e-8,1e-9,1e-7,1e-7]
    numerical=[]
    for i,h in enumerate(steps):
        plus=p.copy();minus=p.copy();plus[i]+=h;minus[i]-=h
        numerical.append((np.dot(F.apply_response(u,e,*plus),weights)-np.dot(F.apply_response(u,e,*minus),weights))/(2*h))
    np.testing.assert_allclose(analytical,numerical,rtol=3e-5,atol=2e-4)


def test_jax_individual_twins_and_identity():
    jax=pytest.importorskip('jax');jax.config.update('jax_enable_x64',True)
    e=np.arange(501)*.01;u=np.exp(-.5*((e-2.7)/.04)**2)*1e3
    for numpy_func,jax_func,args in [
        (F.recalibrate,F.recalibrate_jax,(.012,.001)),
        (F.broaden,F.broaden_jax,(.0002,.00003)),
        (F.si_escape,F.si_escape_jax,(.03,)),
        (F.low_energy_tail,F.low_energy_tail_jax,(.04,.06))]:
        np.testing.assert_allclose(np.asarray(jax_func(u,e,*args)),numpy_func(u,e,*args),atol=2e-9,rtol=1e-10)
    np.testing.assert_allclose(np.asarray(F.apply_response_jax(u,e)),u,atol=1e-9)
    target=np.arange(900)*.005+.1
    np.testing.assert_allclose(np.asarray(F.resample_jax(u,e,target)),F.resample(u,e,target),atol=1e-9)
    weights=np.cos(e)
    tau=.06;h=1e-6
    derivative=jax.grad(lambda t:(F.low_energy_tail_jax(u,e,.05,t)*weights).sum())(tau)
    finite=(np.dot(F.low_energy_tail(u,e,.05,tau+h),weights)-np.dot(F.low_energy_tail(u,e,.05,tau-h),weights))/(2*h)
    assert float(derivative) == pytest.approx(finite,rel=2e-6,abs=1e-5)


def test_jax_survival_adjoint_and_all_parameter_derivatives():
    jax=pytest.importorskip('jax');jax.config.update('jax_enable_x64',True)
    import jax.numpy as jnp
    e=np.arange(601)*.01
    rng=np.random.default_rng(44321)
    templates=rng.gamma(1.5,1.,size=(4,len(e)))
    templates/=templates.sum(1,keepdims=True)
    # Offsets avoid interpolation knots; boundary-supported templates make
    # retention derivatives observable for all seven response parameters.
    p=np.array([.013,-.0013,.0002,.00002,.025,.04,.067])
    survival=F.make_jax_survival(e)
    compiled=jax.jit(lambda p:survival(*p))
    fractions=np.asarray(compiled(jnp.asarray(p)))
    assert fractions.shape == e.shape
    assert fractions.min() >= -1e-12
    assert fractions.max() <= 1+1e-12
    retained=np.asarray(templates@fractions)
    actual=F.apply_response(templates,e,*p).sum(-1)
    np.testing.assert_allclose(retained,actual,atol=2e-12,rtol=2e-12)
    identity=np.asarray(compiled(jnp.array([0.,0.,0.,0.,0.,0.,.06])))
    np.testing.assert_allclose(identity,np.ones(len(e)),atol=1e-12)
    derivative=np.asarray(jax.jit(jax.jacfwd(lambda p:survival(*p)))(jnp.asarray(p)))
    assert derivative.shape == (len(e),7)
    assert np.isfinite(derivative).all()
    steps=[1e-7,1e-8,1e-8,1e-9,1e-7,1e-7,1e-7]
    numerical=[]
    for i,h in enumerate(steps):
        plus=p.copy();minus=p.copy();plus[i]+=h;minus[i]-=h
        numerical.append((F.apply_response(templates,e,*plus).sum(-1)
                          -F.apply_response(templates,e,*minus).sum(-1))/(2*h))
    np.testing.assert_allclose(templates@derivative,np.asarray(numerical).T,
                               rtol=5e-5,atol=2e-7)
