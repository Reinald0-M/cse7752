import sys, numpy as np, pandas as pd
R = sys.argv[1]
std = pd.read_csv(f"{R}/data/txrf-bruker-standards/txrf_std_data.csv")
E = np.array(std.columns[1:], float); S = np.clip(std.iloc[:,1:].to_numpy(float),0,None); els = np.array(std.Element)
m = (E>=1.5)&(E<=14.49)  # the measured-data grid
area_in = S[:,m].sum(1)/S.sum(1)
print('atoms ~empty on 1.5-14.5 keV grid:', [(e, round(a,4)) for e,a in zip(els, area_in) if a<0.05])
keep = area_in>=0.05; S=S[keep]; els=els[keep]
A = S[:,m]; A = A/np.linalg.norm(A,axis=1,keepdims=True)
G = A@A.T; np.fill_diagonal(G,0)
iu = np.triu_indices(len(els),1); order = np.argsort(G[iu])[::-1]
print("most coherent atom pairs on 1.5-14.5 keV grid:")
for k in order[:15]:
    i,j = iu[0][k], iu[1][k]; print(f"  {els[i]:>3}-{els[j]:<3} cos={G[i,j]:.3f}")
B = S[:,m]; B = B/B.sum(1,keepdims=True)
sv = np.linalg.svd(B, compute_uv=False); print("cond number of dictionary:", f"{sv[0]/sv[-1]:.3g}", "smallest sv", f"{sv[-1]:.2e}")

