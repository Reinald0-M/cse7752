"""Compact, slide-sized replot of one cached P1 real-data illustration.

This renderer imports no solver and preserves the complete energy window.
"""
from pathlib import Path
import argparse, hashlib, json, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import fitz

ROOT = Path(__file__).resolve().parents[1]
COLORS = {'Fe':'#d15d35','Ga':'#8060ae','Mn':'#287da8','Cr':'#85a039','Cu':'#ca9429'}
INK = '#193747'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run(data_path, slide_image):
    meta_path = data_path.with_suffix('.json')
    before = {str(p):sha(p) for p in (data_path,meta_path,slide_image)}
    meta = json.loads(meta_path.read_text())
    with np.load(data_path,allow_pickle=False) as z:
        d={k:z[k].copy() for k in z.files}
    e=d['energy_keV']; obs=d['normalized_observed']; fit=d['normalized_fitted']
    comp=d['normalized_components']; bg=d['normalized_background_derived']
    residual=d['residual_normalized']; top=d['displayed_top_indices'].astype(int)
    other_ids=np.setdiff1d(np.arange(len(d['elements'])),top)
    other=comp[other_ids].sum(axis=0)
    rmse=float(d['rmse_norm']); scale=float(d['normalization_scale'])
    # Numeric invariants are checked only to ensure this presentation preserves the saved fit.
    if not np.array_equal(d['observed']/scale,obs):
        raise ValueError('Observed display scale changed')
    np.testing.assert_allclose(comp.sum(0)+bg,fit,rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(residual,(d['observed']-d['fitted'])/scale,rtol=1e-13,atol=1e-14)
    np.testing.assert_allclose(rmse,np.sqrt(np.mean(residual**2)),rtol=1e-12,atol=1e-14)
    shares=np.r_[d['displayed_top_share_percent'],d['other_share_reconstructed_counts_percent'],d['background_share_reconstructed_counts_percent']]
    np.testing.assert_allclose(shares.sum(),100,rtol=1e-12,atol=1e-10)
    labels=[str(d['elements'][i]) for i in top]+['Other','Background']
    colors=[COLORS[x] for x in labels[:5]]+['#9aa5af','#657279']

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':18,
                         'pdf.fonttype':42,'svg.fonttype':'none',
                         'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
                         'text.color':INK})
    fig=plt.figure(figsize=(16.8,4.4),facecolor='white')
    ax=fig.add_axes([.078,.39,.611,.51])
    rr=fig.add_axes([.078,.18,.611,.16],sharex=ax)
    bar=fig.add_axes([.813,.18,.17,.72])
    for a in (ax,rr,bar):
        a.spines[['top','right']].set_visible(False)
        a.spines[['left','bottom']].set_linewidth(.9)
        a.grid(color='#c7d1d9',alpha=.35,lw=.65)
        a.set_axisbelow(True)
        a.tick_params(labelsize=17,pad=3,width=.8,length=4)

    ax.plot(e,obs,color='#717a80',lw=1.45,alpha=.85,label='Observed',zorder=2)
    ax.plot(e,fit,color='#20343c',lw=1.65,ls=(0,(4,2)),label='Total fit',zorder=3)
    for i in top:
        element=str(d['elements'][i])
        ax.plot(e,comp[i],color=COLORS[element],lw=2.0,label=element,zorder=4)
    ax.plot(e,other,color='#9aa5af',lw=1.4,ls=':',label='Other',zorder=3)
    ax.plot(e,bg,color='#657279',lw=1.4,ls='--',label='Background',zorder=3)
    ax.set_xlim(e[0],e[-1]); ax.set_ylim(-.018,1.06)
    ax.set_yticks([0,.5,1]);ax.set_yticklabels(['0','0.5','1.0'])
    ax.tick_params(labelbottom=False)
    ax.set_ylabel('Normalized\nintensity',fontsize=19,labelpad=8)
    ax.set_title('NIST 1640a | P1 decomposition',loc='left',fontsize=22,fontweight='bold',pad=8)
    handles,names=ax.get_legend_handles_labels()
    order=list(range(2,len(names)))+[0,1]
    legend=ax.legend([handles[i] for i in order],[names[i] for i in order],
              loc='upper right',ncol=3,fontsize=15.5,
              frameon=True,facecolor='white',edgecolor='#e4eaee',framealpha=.96,
              handlelength=1.9,columnspacing=.8,handletextpad=.4,
              borderpad=.35,labelspacing=.25,borderaxespad=.35)

    rr.plot(e,residual,color='#3b586e',lw=1.35)
    rr.axhline(0,color='#88979f',lw=.8)
    lim=float(np.abs(residual).max())*1.13
    rr.set_ylim(-lim,lim)
    rr.set_yticks([-.05,0,.05]);rr.set_yticklabels(['-0.05','0','0.05'])
    rr.tick_params(axis='y',labelsize=15.5)
    rr.set_xticks([2,4,6,8,10,12,14])
    rr.set_ylabel('Residual',fontsize=18,labelpad=11)
    rr.set_xlabel('Energy (keV)',fontsize=19,labelpad=4)
    rr.text(.99,.95,f'RMSE = {rmse:.6f}',ha='right',va='top',
            fontsize=17.5,fontweight='bold',color='#087e79',transform=rr.transAxes,
            bbox={'facecolor':'white','edgecolor':'none','alpha':.96,'pad':1.8})

    y=np.arange(len(labels))
    bar.barh(y,shares,height=.60,color=colors)
    bar.set_yticks(y,labels,fontsize=17.5)
    bar.invert_yaxis();bar.set_xlim(0,65)
    bar.set_xticks([0,25,50]);bar.tick_params(axis='x',labelsize=16)
    bar.grid(axis='y',visible=False)
    bar.set_title('Count share (%)',loc='left',fontsize=20,fontweight='bold',pad=8)
    value_text=[]
    for yi,v in zip(y,shares):
        value_text.append(bar.text(v+1.25,yi,f'{v:.2f}%',va='center',ha='left',
                                  fontsize=17.2,fontweight='medium',color=INK))

    # Keep outside labels within the canvas, and make the legend truly in-axes.
    fig.canvas.draw(); renderer=fig.canvas.get_renderer()
    lb=legend.get_window_extent(renderer)
    ab=ax.get_window_extent(renderer)
    if not (ab.x0<=lb.x0 and ab.x1>=lb.x1 and ab.y0<=lb.y0 and ab.y1>=lb.y1):
        raise ValueError('Legend is not inside the spectrum axes')
    all_artists=[a for a in fig.findobj() if isinstance(a,matplotlib.text.Text) and a.get_visible() and a.get_text()]
    overflow=[]
    canvas=fig.bbox
    for a in all_artists:
        b=a.get_window_extent(renderer)
        if b.x0 < -1 or b.y0 < -1 or b.x1 > canvas.x1+1 or b.y1 > canvas.y1+1:
            overflow.append(a.get_text())
    if overflow:
        raise ValueError(f'Text exceeds canvas: {overflow}')
    stem=ROOT/'plots/NIST1640a_P1_Compact'
    for ext in ('png','pdf','svg'):
        fig.savefig(stem.with_suffix('.'+ext),dpi=240,facecolor='white')
    plt.close(fig)

    # Document composition preview: original supplied slide + vector plot below its table.
    # This does not reconstruct or alter any slide text or reported table numbers.
    pix=fitz.Pixmap(str(slide_image));w,h=pix.width,pix.height
    slide=fitz.open();p=slide.new_page(width=w,height=h)
    p.insert_image(p.rect,filename=str(slide_image))
    placement=fitz.Rect(36,314,w-38,314+(w-74)*4.4/16.8)
    vector=fitz.open(stem.with_suffix('.pdf'))
    p.show_pdf_page(placement,vector,0,overlay=True)
    slide_path=ROOT/'plots/Preliminary_Results_Slide_Preview.pdf'
    slide.save(slide_path)
    p.get_pixmap(matrix=fitz.Matrix(1.5,1.5)).save(ROOT/'plots/Preliminary_Results_Slide_Preview.png')
    vector.close();slide.close()

    for p in (data_path,meta_path):
        q=ROOT/'data'/p.name
        if q.exists() and sha(q)!=sha(p):
            raise ValueError('Output snapshot already exists with different values')
        if not q.exists():shutil.copyfile(p,q)
    after={p:sha(p) for p in before}
    if before!=after:
        raise ValueError('An input changed')
    record={'display_only':True,'new_fit':False,'full_observed_window_keV':[float(e[0]),float(e[-1])],
       'n_bins':len(e),'common_normalization_scale':scale,'rmse_normalized':rmse,
       'share_sum_percent':float(shares.sum()),'input_sha256':before,'input_unchanged':True,
       'standalone_size_inches':[16.8,4.4],'aspect_ratio':16.8/4.4,
       'slide_preview_size':[w,h],'plot_placement_on_slide':list(placement),
       'legend_inside_main_axes':True,'text_overflow':overflow,
       'interpretation':'Fixed P1 row-0 example; element assignments provisional; count shares are not concentrations.',
       'font_sizes_pt':{'title':22,'axis_labels':19,'main_ticks':17,'legend':15.5,'share_values':17.2,'RMSE':17.5}}
    (ROOT/'checks/display_validation.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--slide',type=Path,required=True);a=ap.parse_args()
    run(a.data,a.slide)
