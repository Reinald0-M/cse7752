#!/usr/bin/env python3
"""Plot cached P1 decompositions after common-scale DISPLAY normalization.

No solver is imported. Original counts, fits, components and presence calls are
read-only. RMSE is a scalar per spectrum; the plotted lower curve is the signed
normalized residual, not an RMSE curve. Count shares include all fitted signal.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OBS = '#717a80'
TOTAL = '#20343c'
RESIDUAL = '#3b586e'
OTHER = '#9aa5af'
BG = '#657279'
TRUTH = '#9470b1'
ESTIMATE = '#147e79'
ELEMENT_COLORS = {'Fe':'#d15d35','Ga':'#8060ae','Mn':'#287da8','Cr':'#85a039',
                  'Cu':'#ca9429','Ca':'#bd7240','Sr':'#388d75','Si':'#6979ad',
                  'Zn':'#ab6864','K':'#bd5f88','S':'#398f9b'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array(raw,key,shape=None):
    value=np.asarray(raw[key])
    if shape is not None and value.shape!=shape:raise ValueError(f'{key} shape {value.shape} != {shape}')
    if not np.isfinite(value).all():raise ValueError(f'{key} is nonfinite')
    return value


def scalar(raw,key):return float(np.asarray(raw[key]).item())


def color(element):
    if element in ELEMENT_COLORS:return ELEMENT_COLORS[element]
    index=int(hashlib.sha256(str(element).encode()).hexdigest()[:8],16)%10
    return plt.get_cmap('tab10')(index)


def display_name(meta):
    value=str(meta.get('dataset',meta.get('case_id','')))
    return {'nist-1640a-restr':'NIST 1640a','nist-1643f-restr':'NIST 1643f',
            'train_raw':'TXRF train','independent_clean_null_validation':'Known synthetic mixture'}.get(value,value)


def load_case(path):
    p=Path(path).resolve();mp=p.with_suffix('.json');meta=json.loads(mp.read_text())
    if int(meta.get('row',0))!=0:raise ValueError('Only the fixed original row 0 is supported')
    with np.load(p,allow_pickle=False) as z:raw={k:z[k] for k in z.files}
    elements=np.asarray(raw['elements']).astype(str);m=len(elements)
    coef=array(raw,'coef',(m,));present=np.asarray(raw['present'],bool)
    if present.shape!=(m,):raise ValueError('present shape mismatch')
    result={'path':p,'meta_path':mp,'meta':meta,'raw':raw,'elements':elements,'coef':coef,
            'present':present,'case_id':str(meta.get('case_id',p.stem)),
            'input_npz_sha256':sha(p),'input_json_sha256':sha(mp)}
    if meta.get('case_kind')=='synthetic_coefficients_only':
        if 'fitted' in raw or 'normalized_fitted' in raw:raise ValueError('No cached synthetic fitted spectrum may be invented')
        truth=array(raw,'truth_coef_retained',(m,));s=scalar(raw,'coefficient_normalization_scale')
        if s<=0 or not np.isclose(s,truth.sum(),rtol=1e-12,atol=1e-10):raise ValueError('Synthetic scale must equal total TRUE retained counts')
        tn=array(raw,'truth_coef_normalized',(m,));cn=array(raw,'coef_normalized',(m,))
        np.testing.assert_allclose(tn,truth/s,rtol=1e-13,atol=1e-14)
        np.testing.assert_allclose(cn,coef/s,rtol=1e-13,atol=1e-14)
        result.update(synthetic=True,truth=truth,truth_norm=tn,coef_norm=cn,scale=s)
        return result
    e=array(raw,'energy_keV');n=len(e)
    if e.ndim!=1 or np.any(np.diff(e)<=0):raise ValueError('Energy not increasing')
    obs=array(raw,'observed',(n,));fitted=array(raw,'fitted',(n,));comp=array(raw,'components',(m,n));bg=array(raw,'background_derived',(n,))
    s=scalar(raw,'normalization_scale')
    if s<=0 or s!=float(obs.max()):raise ValueError('Display scale must equal observed maximum')
    yn=array(raw,'normalized_observed',(n,));fn=array(raw,'normalized_fitted',(n,));cn=array(raw,'normalized_components',(m,n));bn=array(raw,'normalized_background_derived',(n,));res=array(raw,'residual_normalized',(n,))
    for value,original in [(yn,obs),(fn,fitted),(cn,comp),(bn,bg)]:np.testing.assert_allclose(value,original/s,rtol=1e-13,atol=1e-14)
    np.testing.assert_allclose(res,(obs-fitted)/s,rtol=1e-13,atol=1e-14)
    np.testing.assert_allclose(cn.sum(0)+bn,fn,rtol=1e-10,atol=1e-12)
    rmse=scalar(raw,'rmse_norm');np.testing.assert_allclose(rmse,np.sqrt(np.mean(res**2)),rtol=1e-12,atol=1e-14)
    share=array(raw,'elemental_share_reconstructed_counts_percent',(m,));bshare=scalar(raw,'background_share_reconstructed_counts_percent')
    np.testing.assert_allclose(share,comp.sum(1)/fitted.sum()*100,rtol=1e-11,atol=1e-10)
    np.testing.assert_allclose(share.sum()+bshare,100.,rtol=1e-12,atol=1e-10)
    top=[int(i) for i in meta.get('top_component_indices',[])]
    if len(top)>5 or len(set(top))!=len(top):raise ValueError('Invalid top indices')
    if any(not present[i] or coef[i]<=0 for i in top):raise ValueError('Top rule changed')
    others=np.setdiff1d(np.arange(m),top);other=cn[others].sum(0);oshare=float(share[others].sum())
    result.update(synthetic=False,e=e,obs=yn,fitted=fn,components=cn,bg=bn,residual=res,
                  top=top,other=other,share=share,bshare=bshare,oshare=oshare,rmse=rmse,scale=s)
    return result


def style(ax):
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.17,color='#91a0aa',lw=.65);ax.set_axisbelow(True)


def spectral_panel(ax,c,small=False):
    e=c['e']
    ax.plot(e,c['obs'],color=OBS,lw=.8,alpha=.8,label='Observed',zorder=2)
    ax.plot(e,c['fitted'],color=TOTAL,lw=1.0,ls=(0,(4,2)),label='Total fit',zorder=3)
    for i in c['top']:ax.plot(e,c['components'][i],color=color(c['elements'][i]),lw=1.5 if not small else 1.15,label=c['elements'][i],zorder=4)
    ax.plot(e,c['other'],color=OTHER,lw=.9,ls=':',label='Other elements',zorder=3)
    ax.plot(e,c['bg'],color=BG,lw=1.05,ls='--',label='Background',zorder=3)
    hi=max(1.,float(c['fitted'].max()),float(c['components'].max()),float(c['bg'].max()))
    lo=min(0.,float(c['bg'].min()))
    ax.set(xlim=(float(e.min()),float(e.max())),ylim=(lo,hi*1.08))
    ax.set_ylabel('Normalized intensity',fontsize=10 if small else 11)
    style(ax)


def residual_panel(ax,c,small=False):
    ax.plot(c['e'],c['residual'],color=RESIDUAL,lw=.9)
    ax.axhline(0,color='#84939c',lw=.8)
    lim=max(float(np.abs(c['residual']).max())*1.12,1e-6)
    ax.set(xlim=(float(c['e'].min()),float(c['e'].max())),ylim=(-lim,lim),xlabel='Energy (keV)')
    ax.set_ylabel('(Observed - fit) / s',fontsize=9 if small else 10)
    ax.set_title('Normalized residual',loc='left',fontsize=10 if small else 11,pad=8)
    ax.set_title(f"RMSE = {c['rmse']:.4g}",loc='right',fontsize=10 if small else 11,pad=8,color='#1e635e',fontweight='bold')
    style(ax)


def shares_panel(ax,c,small=False):
    labels=[c['elements'][i] for i in c['top']]+[('Other' if small else 'Other elements'),'Background']
    vals=[float(c['share'][i]) for i in c['top']]+[c['oshare'],c['bshare']]
    colors=[color(c['elements'][i]) for i in c['top']]+[OTHER,BG]
    y=np.arange(len(labels));ax.barh(y,vals,color=colors,height=.62)
    ax.set_yticks(y,labels,fontsize=9 if small else 11);ax.invert_yaxis()
    maxv=max(max(vals),1.);ax.set_xlim(0,maxv*1.24)
    for i,value in enumerate(vals):ax.text(value+maxv*.025,i,f'{value:.2f}%',va='center',fontsize=8.6 if small else 10.5,color='#283f4e')
    ax.set_xlabel('Share of reconstructed counts (%)',fontsize=9.3 if small else 10.6)
    ax.set_title('Fitted count contributions' if not small else 'Integrated count allocation',loc='left',fontsize=11 if not small else 10.5,pad=9)
    style(ax);ax.grid(axis='y',visible=False)
    return labels,vals


def real_figure(c):
    fig=plt.figure(figsize=(16,9),facecolor='white')
    gs=fig.add_gridspec(2,2,width_ratios=[2.08,1],height_ratios=[2.25,1],left=.07,right=.965,bottom=.18,top=.755,wspace=.37,hspace=.38)
    ax=fig.add_subplot(gs[0,0]);rr=fig.add_subplot(gs[1,0],sharex=ax);bar=fig.add_subplot(gs[:,1])
    spectral_panel(ax,c);ax.tick_params(labelbottom=False)
    ax.set_title('Elemental components in the full observed window',loc='left',fontsize=12,pad=10)
    residual_panel(rr,c);shares_panel(bar,c)
    handles,labels=ax.get_legend_handles_labels();order=list(range(2,len(labels)))+[0,1]
    fig.legend([handles[i] for i in order],[labels[i] for i in order],loc='upper left',bbox_to_anchor=(.07,.855),ncols=5,frameon=False,fontsize=10.1,handlelength=2.3,columnspacing=1.6)
    fig.text(.07,.958,f'{display_name(c["meta"])} | Normalized spectral decomposition',va='top',fontsize=22,fontweight='bold',color='#183242')
    fig.text(.07,.91,'Frozen Phase 1 | fixed original row 0 | one observed-peak scale for all spectral curves',va='top',fontsize=12.1,color='#536673')
    fig.text(.07,.115,f"Common scale s = max(observed) = {c['scale']:,.0f} counts/channel. RMSE is computed across the entire observed window.",fontsize=10.6,color='#3e5b68')
    fig.text(.07,.075,'Elemental assignments are provisional; integrated spectral count shares are not chemical concentrations.',fontsize=10.4,color='#916027')
    fig.text(.07,.04,'Fixed first-row illustration, not cohort performance. Original fit and detection calls unchanged; background is a derived remainder.',fontsize=9.8,color='#687780')
    return fig


def synthetic_figure(c):
    truth=c['truth_norm']*100;est=c['coef_norm']*100
    ids=np.flatnonzero((c['truth']>0)|c['present']);ids=ids[np.argsort(-c['truth'][ids],kind='stable')]
    if len(ids)>12:raise ValueError('Do not omit true components or detected extras')
    fig=plt.figure(figsize=(16,9),facecolor='white');gs=fig.add_gridspec(1,2,left=.08,right=.965,bottom=.23,top=.72,width_ratios=[1.25,1],wspace=.26)
    ax=fig.add_subplot(gs[0]);tab=fig.add_subplot(gs[1]);y=np.arange(len(ids))
    ax.barh(y-.18,truth[ids],height=.34,color=TRUTH,alpha=.88,label='Known true contribution')
    ax.barh(y+.18,est[ids],height=.34,color=ESTIMATE,label='P1 estimated contribution')
    ax.set_yticks(y,c['elements'][ids]);ax.invert_yaxis();ax.set_xlabel('Percent of total TRUE elemental counts (%)',fontsize=11)
    ax.set_title('True components + detected extras',loc='left',fontsize=12,pad=11);ax.legend(loc='lower right',frameon=True,fontsize=10)
    style(ax);tab.axis('off')
    rows=[]
    for i in ids:
        err=(c['coef'][i]/c['truth'][i]-1)*100 if c['truth'][i]>0 else None
        rows.append([c['elements'][i],f'{truth[i]:.3f}',f'{est[i]:.3f}',f'{err:+.2f}%' if err is not None else 'n/a'])
    table=tab.table(cellText=rows,colLabels=['Element','Truth (%)','Estimate (%)','Rel. error'],colWidths=[.16,.28,.28,.28],cellLoc='center',bbox=[0,.20,1,.62])
    table.auto_set_font_size(False);table.set_fontsize(11)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor('#d3dde2')
        if i==0:cell.set_facecolor('#e7eff0');cell.set_text_props(weight='bold',color='#24404d')
        elif i%2:cell.set_facecolor('#f4f7f8')
    tab.set_title('Same truth-total scale for both',loc='left',fontsize=12,pad=11)
    true=c['truth']>0;tp=int(np.count_nonzero(true&c['present']));fp=int(np.count_nonzero(~true&c['present']));fn=int(np.count_nonzero(true&~c['present']))
    others=(~true)&(~c['present'])
    tab.text(0,.08,f'This fixed row only: TP={tp}, FP={fp}, FN={fn}.',transform=tab.transAxes,fontsize=11,color='#355568')
    tab.text(0,-.02,f'Other non-detected fitted signal: {est[others].sum():.3f}% of true total.',transform=tab.transAxes,fontsize=10,color='#697a85')
    fig.text(.07,.955,'Known mixture | Normalized coefficient decomposition',va='top',fontsize=22,fontweight='bold',color='#183242')
    fig.text(.07,.902,'Previously evaluated clean-validation mixture | fixed row 0 | Ti / Cr / Tm',va='top',fontsize=12,color='#536673')
    fig.text(.07,.843,'Archived optimizer did not report convergence (400-iteration cap). No refit was performed.',va='top',fontsize=11.2,fontweight='bold',color='#a05c25')
    fig.text(.07,.795,f"One common coefficient scale: total true elemental counts = {c['scale']:,.3f}. Estimates are not forced to sum to 100%.",va='top',fontsize=11,color='#3b5b68')
    fig.text(.07,.15,'Coefficient comparison only: no fitted spectrum or background was cached, so no spectral RMSE is reported.',fontsize=11,fontweight='bold',color='#93602d')
    fig.text(.07,.105,'True and estimated coefficients share the same true-total denominator. The percentages describe spectral counts, not concentration.',fontsize=10.5,color='#536b78')
    fig.text(.07,.06,'Single fixed-row illustration, not a new benchmark or confidence guarantee. No total spectrum was fabricated.',fontsize=10.2,color='#687780')
    return fig


def overview_figure(cases):
    real=[c for c in cases if not c['synthetic']]
    fig=plt.figure(figsize=(17,10),facecolor='white')
    outer=fig.add_gridspec(1,len(real),left=.085,right=.975,bottom=.20,top=.79,wspace=.34)
    for k,c in enumerate(real):
        gs=outer[k].subgridspec(3,1,height_ratios=[2.4,1,2.1],hspace=.48)
        ax=fig.add_subplot(gs[0]);rr=fig.add_subplot(gs[1],sharex=ax);bar=fig.add_subplot(gs[2])
        spectral_panel(ax,c,True);ax.tick_params(labelbottom=False);ax.set_title(display_name(c['meta']),loc='left',fontsize=14,pad=10)
        residual_panel(rr,c,True);shares_panel(bar,c,True)
        ax.tick_params(labelsize=9);rr.tick_params(labelsize=8.5);bar.tick_params(labelsize=8.5)
        if k==0:
            handles,labels=ax.get_legend_handles_labels();global_h=[handles[i] for i in [0,1,-2,-1]];global_l=[labels[i] for i in [0,1,-2,-1]]
    fig.legend(global_h,global_l,loc='upper center',bbox_to_anchor=(.51,.858),ncols=4,frameon=False,fontsize=10.6,handlelength=2.5)
    fig.text(.06,.96,'Normalized spectral decomposition | Frozen Phase 1',fontsize=23,fontweight='bold',color='#183242',va='top')
    fig.text(.06,.91,'One observed-peak scale per spectrum, shared by observed, total fit, all elemental curves and background.',fontsize=12,color='#536673',va='top')
    fig.text(.06,.14,'Colored curves match the component bars. All fitted signal is retained; remaining elements are grouped as Other.',fontsize=10.5,color='#3e5b68')
    fig.text(.06,.10,'Fixed first-row illustrations, not cohort performance. Real elemental assignments are provisional; count shares are not concentrations.',fontsize=10.5,color='#93602d')
    fig.text(.06,.06,'Lower curves are normalized residuals; RMSE is one scalar per spectrum across the full observed window. Original fits were not changed.',fontsize=10.3,color='#687780')
    return fig


def save_figure(fig,stem,gallery=None):
    rows=[]
    for suffix in ['png','svg','pdf']:
        p=stem.with_suffix('.'+suffix);fig.savefig(p,dpi=240,facecolor='white',metadata={'Creator':'CSE7752 normalized decomposition display'})
        rows.append({'path':str(p),'size_bytes':p.stat().st_size,'sha256':sha(p)})
    if gallery is not None:gallery.savefig(fig,facecolor='white')
    plt.close(fig);return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--case',type=Path,action='append',required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'path'})
    cases=[load_case(p) for p in args.case]
    if len(cases)!=4 or sum(not c['synthetic'] for c in cases)!=3:raise ValueError('Expected the fixed 3 real + 1 coefficient-only cases')
    record={'purpose':'Normalized display emphasizing decomposition; no new model fit','renderer_sha256':sha(__file__),
            'normalization':'Each REAL case uses s=max(observed); observed/fitted/ALL components/background share s. Synthetic coefficients share total true elemental counts.',
            'bottom_panel':'Signed normalized residual (observed-fitted)/s; RMSE is one scalar, not a per-channel RMSE curve',
            'share_denominator':'All reconstructed counts including every fitted element and derived background','cases':[]}
    gallery=out/'CSE7752_Normalized_Decomposition.pdf'
    with PdfPages(gallery,metadata={'Title':'CSE7752 normalized spectral decomposition','Author':'CSE7752 project','Subject':'Common-scale element contributions and normalized residuals with scalar RMSE'}) as pdf:
        for c in cases:
            outputs=save_figure(synthetic_figure(c) if c['synthetic'] else real_figure(c),out/c['case_id'],pdf)
            record['cases'].append({'case_id':c['case_id'],'input_npz':str(c['path']),'input_npz_sha256':c['input_npz_sha256'],'input_json_sha256':c['input_json_sha256'],
                                    'synthetic_coefficients_only':c['synthetic'],'rmse_norm':None if c['synthetic'] else c['rmse'],'scale':c['scale'],'outputs':outputs})
        overview=save_figure(overview_figure(cases),out/'normalized_decomposition_overview')
    record['overview_outputs']=overview;record['gallery']={'path':str(gallery),'sha256':sha(gallery),'size_bytes':gallery.stat().st_size,'pages':len(cases)}
    if sha(__file__)!=record['renderer_sha256']:raise RuntimeError('Renderer changed while plotting')
    for c in cases:
        if sha(c['path'])!=c['input_npz_sha256'] or sha(c['meta_path'])!=c['input_json_sha256']:raise RuntimeError('Input data changed while plotting')
    (out/'figure_index.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps({'out':str(out),'gallery':record['gallery']},indent=2))


if __name__=='__main__':main()
