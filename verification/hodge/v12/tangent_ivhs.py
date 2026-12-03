"""First-order IVHS rank recovery along a marked-incidence tangent (odd sector)."""
import numpy as np,sys
from pathlib import Path
from itertools import product,combinations_with_replacement,combinations
root=Path(__file__).resolve().parents[1]/'checks';sys.path.insert(0,str(root))
import finite_field as ff
w=np.load(sys.argv[1]);p=int(w['p']);ff.p=p;rank,null,rref=ff.rank,ff.null,ff.rref
A,C,K,O=[w[x] for x in ('A','C','K','OS')]; n=len(C); path=Path(sys.argv[1]).parent
z=np.load(path/f'normal{n}_deform.npz');dA,dC,dK,df,F,f=[z[x] for x in ('dA','dC','dK','df','F','f')];
v=np.load(path/f'ivhs{n}_parity1.npz');D,N,ij=[v[x] for x in ('D','N','ij')];sym=list(combinations_with_replacement(range(6),2));alt=list(combinations(range(6),2)); tri=list(combinations_with_replacement(range(3),2));inv2=pow(2,-1,p)
def toF(f):
 M=np.zeros((3,3),dtype=np.int64)
 for (i,j),a in zip(tri,f):M[i,j]=M[j,i]=a*(1 if i==j else inv2)%p
 return M
# derivative of O, evaluated in the same normalization as original normal
DO=[]
for c,k,dc,dk,ff,dff in zip(C,K,dC,dK,F,df):
 W=k@ff@k.T%p;dW=(dk@ff@k.T+k@ff@dk.T+k@toF(dff)@k.T)%p
 DO.append([(dc[t]*W[i,j]+c[t]*dW[i,j])*(1 if i==j else 2)%p for t in range(6) for i,j in sym])
DO=np.array(DO)
def jac(A):
 J=[]
 for i,j in product(range(6),repeat=2):
  for axis in range(3):
   a=np.zeros_like(A)
   if axis==0:a[i,:,:]=A[j,:,:]
   if axis==1:a[:,i,:]=A[:,j,:]
   if axis==2:a[:,:,i]=A[:,:,j]
   J.append(a.ravel())
 return np.array(J)%p
J,dJ=jac(A),jac(dA); idx=lambda c,i,j:36*c+6*i+j
JA=np.array([J[:,idx(c,i,j)]-J[:,idx(c,j,i)] for c in range(6) for i,j in alt]).T%p
dJA=np.array([dJ[:,idx(c,i,j)]-dJ[:,idx(c,j,i)] for c in range(6) for i,j in alt]).T%p
NA=np.array([D[n:,idx(c,i,j)] for c in range(6) for i,j in alt]).T
# solve derivative of alternating null basis, keeping original free coordinates constant
_,piv=rref(JA);_,rows=rref(JA[:,piv].T); M=JA[np.ix_(rows,piv)];B=-(dJA@NA.T)[rows]%p
R,pp=rref(np.column_stack([M,B]));assert pp==list(range(len(piv)));dNA=np.zeros_like(NA);dNA[:,piv]=R[:,len(piv):].T
assert not np.any((JA@dNA.T+dJA@NA.T)%p)
dD=np.zeros_like(D)
for j,(c,u,v) in enumerate(product(range(6),range(6),range(6))):
 if u<=v:
  z=c*21+sym.index((u,v));dD[:n,j]=DO[:,z]*(1 if u==v else inv2)%p;dD[:n,idx(c,v,u)]=dD[:n,j]
 if u<v:
  z=c*15+alt.index((u,v));dD[n:,j]=dNA[:,z];dD[n:,idx(c,v,u)]=-dNA[:,z]%p
assert not np.any((J@dD.T+dJ@D.T)%p)
print('PASS differentiated degree-one constraints',flush=True)
mons=list(product(range(6),repeat=3));seen={};pairs=[]
for i,j in combinations_with_replacement(range(216),2):
 key=tuple(tuple(sorted((a,b))) for a,b in zip(mons[i],mons[j]));
 if key in seen:pairs.append((i,j,*seen[key]))
 else:seen[key]=(i,j)
pairs=np.array(pairs);i,j=ij.T;V=D.T;dV=dD.T
# odd pairs always have distinct entries
assert np.all(i!=j)
def rel(P,derivative=False):
 a,b,c,d=P.T
 def pr(a,b):
  a=a[:,None];b=b[:,None]
  if derivative:return dV[a,i]*V[b,j]+V[a,i]*dV[b,j]+dV[a,j]*V[b,i]+V[a,j]*dV[b,i]
  return V[a,i]*V[b,j]+V[a,j]*V[b,i]
 return (pr(a,b)-pr(c,d))%p
M=np.concatenate([rel(pairs[a:a+256]) for a in range(0,len(pairs),256)])
B=np.concatenate([rel(pairs[a:a+256],True)@N%p for a in range(0,len(pairs),256)])
assert not np.any(M@N%p)
# Choose independent columns using null basis: free coordinates from rref N.T.
_,free=rref(N.T); piv=[a for a in range(M.shape[1]) if a not in free];r=len(piv)
# select independent rows by blocked elimination of transposed matrix, only sample first, verify all afterwards
rng=np.random.default_rng(20261205); sel=rng.permutation(len(M))[:3*r];_,rows0=rref(M[np.ix_(sel,piv)].T);rows=sel[rows0];assert len(rows)==r
Q=M[np.ix_(rows,piv)];R,pp=rref(np.column_stack([Q,B[rows]]));assert pp==list(range(r));X=R[:,r:]
E=(B-M[:,piv]@X)%p; rr=rank(E);print('base odd quotient',N.shape[1],'first-order obstruction rank',rr,'residual upper bound',N.shape[1]-rr,flush=True)
np.savez(path/f'ivhs{n}_first_order.npz',rows=rows,piv=piv,correction=X,residual=E,dD=dD,p=p)
