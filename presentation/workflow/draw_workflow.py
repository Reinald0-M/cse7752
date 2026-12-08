"""Render the verified B0/P1 workflows; no model/data files are modified."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, PathPatch
from matplotlib.path import Path as MPath

OUT = Path(__file__).resolve().parent
plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none',
                     'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans'})
W, H = 1920, 1080
fig = plt.figure(figsize=(W/100, H/100), dpi=100, facecolor='white')
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
ink = '#19283A'; gray = '#536173'; line = '#A9B7C6'
blue = '#285D9F'; teal = '#087E79'

def text(x, y, s, size=24, color=ink, weight='normal', ha='left', **kw):
    return ax.text(x, y, s, fontsize=size*.72, color=color, fontweight=weight,
                   ha=ha, va='center', **kw)

def box(x, y, w, h, edge, fill='white', radius=14, lw=1.5):
    p = FancyBboxPatch((x,y), w,h, boxstyle=f'round,pad=0,rounding_size={radius}',
                      linewidth=lw, edgecolor=edge, facecolor=fill)
    ax.add_patch(p); return p

def arrow(points, color=line, width=2, style='-|>', mutation=18):
    codes = [MPath.MOVETO] + [MPath.LINETO]*(len(points)-1)
    a = FancyArrowPatch(path=MPath(points,codes), arrowstyle=style, color=color,
                        linewidth=width, mutation_scale=mutation, zorder=3)
    ax.add_patch(a)

def step(x, y, w, h, num, title, details, color):
    box(x,y,w,h,color)
    ax.add_patch(plt.Circle((x+31,y+32),17,facecolor=color,edgecolor='none'))
    text(x+31,y+32,str(num),21,'white','bold',ha='center')
    text(x+61,y+31,title,28,color,'bold')
    for yy, ss in details:
        text(x+27,y+yy,ss,24)

text(960,43,'Spectral Decomposition: Original B0 vs P1',43,weight='bold',ha='center')
text(960,83,'Estimate non-negative elemental contributions using a known spectral dictionary',25,gray,ha='center')
box(90,119,1740,61,'#CCD6E0','#F2F5F8',radius=12)
text(960,150,r'Shared inputs: observed mixture $y$  +  single-element reference dictionary $D$',28,ha='center')
arrow([(505,180),(505,210)],blue)
arrow([(1415,180),(1415,210)],teal)

for x,c,fill,title,sub in [
    (70,blue,'#F3F7FC','B0  |  Original baseline','Fit the background-corrected, normalized spectrum'),
    (980,teal,'#F0F8F6','P1  |  Physics-structured inverse solver','Fit raw counts with background and detector response')]:
    box(x,210,870,777,'#E1E7ED',fill,radius=18,lw=1)
    text(x+27,242,title,32,c,'bold')
    text(x+27,278,sub,24,gray)

step(90,310,830,106,1,'Preprocess the mixture',[
    (64,'Interpolate onto the reference energy grid.'),
    (90,'AsLS background subtraction; clip negative bins to zero.')],blue)
step(90,453,830,119,2,'Normalize the spectral shapes',[
    (68,'Divide the corrected mixture and each reference by its sum.'),
    (97,r'Prepared data: normalized mixture $\tilde y$ and dictionary $\tilde D$.')],blue)
step(90,610,830,151,3,'Fit non-negative Ridge regression',[
    (78,r'$\hat w=\arg\min_{w\geq0}\;\|\tilde y-\tilde D w\|_2^2+\lambda\|w\|_2^2$'),
    (124,r'One coefficient vector per mixture; $\lambda=10^{-6}$.')],blue)

step(1000,310,830,106,1,'Retain the observed counts',[
    (64,'Keep the mixture counts; no background subtraction.'),
    (90,'Normalize references; resample onto the observation grid.')],teal)
step(1000,453,830,119,2,'Build the physical forward model',[
    (69,r'$y_i\sim\mathrm{Poisson}(\mu_i),\qquad\mu=R_\theta(Da)+B\beta$'),
    (99,r'$R_\theta$: detector response; $B\beta$: non-negative spline background.')],teal)
step(1000,610,830,151,3,'Jointly fit the Poisson model',[
    (68,r'Estimate $a,\beta\geq0$ and bounded response parameters $\theta$.'),
    (99,'NNLS initialization → joint L-BFGS-B optimization.'),
    (129,'Refine amplitudes; prune coherent candidates using BIC.')],teal)
for x,c in [(505,blue),(1415,teal)]:
    arrow([(x,416),(x,453)],c)
    arrow([(x,572),(x,610)],c)

# Iteration updates the same generative model, rather than a learned neural net.
arrow([(1830,680),(1856,680),(1856,507),(1830,507)],teal,1.8,mutation=15)
text(1881,593,r'update $a,\beta,\theta$',20,teal,ha='center',rotation=90)

for x,c in [(90,blue),(1000,teal)]:
    center=x+415
    arrow([(center,761),(center,783),(x+200,783),(x+200,809)],c)
    arrow([(center,783),(x+630,783),(x+630,809)],c)
    box(x,809,400,155,c)
    box(x+430,809,400,155,c)

text(115,838,'Spectrum reconstruction',25,blue,'bold')
text(115,883,r'$\hat{\tilde y}=\tilde D\hat w$',29)
text(115,925,'Compare to the normalized mixture.',19,gray)
text(115,948,'Reconstruction RMSE.',21,gray)

text(545,838,'Element reporting',25,blue,'bold')
text(545,875,r'With $\max(w)>0$, report if',21)
text(545,909,r'$w_e\geq0.1\,\max_k(w_k)$.',25)
text(545,948,'Relative weights: w / sum(w).',21,gray)

text(1025,838,'Spectrum reconstruction',25,teal,'bold')
text(1025,883,r'$\hat\mu=R_{\hat\theta}(D\hat a)+B\hat\beta$',27)
text(1025,925,'Compare to raw observed counts.',20,gray)
text(1025,948,'Reconstruction RMSE.',21,gray)

text(1455,838,'Element inference',25,teal,'bold')
text(1455,881,r'Fisher SE → $z=a\,/\,\mathrm{SE}$.',24)
text(1455,916,'Frozen empirical thresholds per element.',18,gray)
text(1455,948,'Contributions + provisional detections.',19,gray)

text(960,1020,'B0: remove background, then fit shapes.     P1: fit signal, background and response together.',26,ink,'bold',ha='center')
text(960,1056,'Both solve for non-negative spectral contributions. Neither is a trained neural network; coefficients are not automatically concentrations (ppm).',20,gray,ha='center')

for ext in ['png','svg','pdf']:
    name=OUT/f'CSE7752_B0_vs_P1_Workflow.{ext}'
    fig.savefig(name,dpi=180 if ext=='png' else 100,facecolor='white')
    print(name)
plt.close(fig)
