"""Scratch-only diagnostic of a frozen reconstruction solver snapshot.

No production source, tests, harness, data, or calibration certificates are edited.
The fixture is the independently constructed response test, not a harness seed.
"""
from pathlib import Path
from importlib import util
from types import ModuleType
import hashlib
import json
import time

import numpy as np
from scipy.stats import theilslopes


OUT = Path(__file__).resolve().parent
REPO = Path('/workspace/scratch/d15a41d72544/cse7752-rebuild')
snapshot = OUT/'snapshot/src/poisson_decomp.py'
source = snapshot.read_text()
theta_literal = 'theta = np.array([0., 0., .08, .5, .1, .05]) if fit_nuisance else np.zeros(6)'
assert source.count(theta_literal) == 1
assert source.count('"maxcor": 20') == 1
diagnostic_source = source.replace(theta_literal,
    'theta = np.array(_DIAG_INITIAL_THETA) if fit_nuisance else np.zeros(6)')
diagnostic_source = diagnostic_source.replace('"maxcor": 20', '"maxcor": _DIAG_MAXCOR')

spec = util.spec_from_file_location('independent_recovery_fixture', REPO/'tests/test_solver_recovery.py')
fixture = util.module_from_spec(spec); spec.loader.exec_module(fixture)
elements = ('Si', 'Fe', 'Cu', 'Zn')
energy, templates = fixture._templates(elements)
rng = np.random.default_rng(901001)
truth_counts = rng.uniform(500_000., 1_200_000., size=len(elements))
true_offset = .013
true_sigma64 = .025
observed = fixture._independent_response(truth_counts @ templates, energy, true_offset,
                                         true_sigma64, .01) + 1.


def local_centroid(values, center, halfwidth=.18):
    window = np.abs(energy-center) <= halfwidth
    energies = energy[window]
    values = values[window]
    edge_count = max(2, len(values)//8)
    background = np.linspace(np.median(values[:edge_count]),
                             np.median(values[-edge_count:]), len(values))
    net = np.maximum(values-background, 0)
    return float(net @ energies/net.sum())


line_centroids = []
for element, template in zip(elements, templates):
    peak_energy = float(energy[np.argmax(template)])
    template_center = local_centroid(template, peak_energy)
    observed_center = local_centroid(observed, peak_energy)
    line_centroids.append({'element':element, 'template_centroid_keV':template_center,
                           'observed_centroid_keV':observed_center,
                           'displacement_keV':observed_center-template_center})
centers = np.array([p['template_centroid_keV'] for p in line_centroids])
displacements = np.array([p['displacement_keV'] for p in line_centroids])
gain_init, _, _, _ = theilslopes(displacements, centers)
offset_init = float(np.median(displacements-gain_init*centers))
gain_init = float(np.clip(gain_init, -.01, .01))
offset_init = float(np.clip(offset_init, -.05, .05))
initial = {'local_centroid_rows':line_centroids,
           'data_derived_offset_keV':offset_init, 'data_derived_gain':gain_init,
           'method':'Local baseline-subtracted template/observation centroids and robust Theil-Sen affine regression. No true offset or gain is used by this initializer.'}
(OUT/'initialization.json').write_text(json.dumps(initial,indent=2)+'\n')
print(json.dumps(initial,indent=2),flush=True)


def new_module(name, theta, maxcor):
    module = ModuleType(name)
    module.__file__ = str(snapshot)
    module._DIAG_INITIAL_THETA = theta
    module._DIAG_MAXCOR = maxcor
    exec(compile(diagnostic_source, str(snapshot), 'exec'), module.__dict__)
    return module


cases = [('knots12',12,20,None), ('knots20',20,20,None), ('knots36',36,20,None),
         ('maxcor50',36,50,None), ('maxcor100',36,100,None),
         ('centroid_init',36,20,(offset_init,gain_init)),
         ('centroid_init_maxcor50',36,50,(offset_init,gain_init)),
         ('centroid_init_knots12',12,20,(offset_init,gain_init))]
rows = []
for name, knots, maxcor, improved_start in cases:
    theta = [0.,0.,.08,.5,.1,.05]
    if improved_start:
        theta[:2] = [improved_start[0]/.05, improved_start[1]/.01]
    module = new_module('diag_'+name, theta, maxcor)
    options = {'dictionary_path':str(REPO/'data/txrf-bruker-standards/txrf_std_data.csv'),
               'elements':list(elements),'fit_nuisance':True,'workers':1,'max_iter':400,
               'background_knots':knots,'detection_threshold':0.,'return_fitted':True}
    for temperature in ('cold','warm'):
        started=time.monotonic()
        result=module.decompose(observed[None,:],energy,options)
        elapsed=time.monotonic()-started
        n=result['nuisance'][0]
        row={'case':name,'background_knots':knots,'maxcor':maxcor,
             'initial_offset_keV':theta[0]*.05,'initial_gain':theta[1]*.01,
             'temperature':temperature,'runtime_s':elapsed,
             'offset_keV':n['offset_keV'],'offset_error_eV':1000*(n['offset_keV']-true_offset),
             'gain':n['gain'],'sigma64_keV':n['sigma64_keV'],
             'sigma64_error_eV':1000*(n['sigma64_keV']-true_sigma64),
             'converged':n['converged'],'iterations':n['n_iterations'],
             'deviance':float(result['deviance'][0]),'phi':n['phi'],
             'gradient_inf':n['raw_gradient_inf'],
             'message':n['optimizer_message']}
        rows.append(row)
        (OUT/'comparison.json').write_text(json.dumps({'fixture_seed':901001,
            'fixture_true_offset_keV':true_offset,'fixture_true_sigma64_keV':true_sigma64,
            'snapshot_solver_sha256':hashlib.sha256(snapshot.read_bytes()).hexdigest(),
            'rows':rows},indent=2)+'\n')
        print(json.dumps(row),flush=True)
