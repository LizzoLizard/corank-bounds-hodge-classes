"""Test a first-order deformation of the marked normal matrices and rank-one span."""
from pathlib import Path
from itertools import combinations
import numpy as np,sys
root=Path(__file__).resolve().parents[1]/'checks';sys.path.insert(0,str(root))
import finite_field as ff
file=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('witness17_p101.npz')
w=np.load(file);A,C,K,O,OA=(w[x] for x in ('A','C','K','OS','OA'));p=int(w['p']);ff.p=p;rank,null,rref=ff.rank,ff.null,ff.rref;n=len(C);rng=np.random.default_rng(20261204)
tri=np.triu_indices(3); sym=list(zip(*np.triu_indices(6)))
def solve(M,b):
 z,piv=rref(np.column_stack([M,b]));n=M.shape[1];assert n not in piv
 x=np.zeros(n,dtype=np.int64);x[piv]=z[:len(piv),n];assert np.array_equal(M@x%p,b%p);return x
def toF(f):
 F=np.zeros((3,3),dtype=np.int64)
 for (i,j),v in zip(zip(*tri),f):F[i,j]=F[j,i]=v*(1 if i==j else pow(2,-1,p))%p
 return F
def det3(M):return int(sum(M[0,i]*(M[1,(i+1)%3]*M[2,(i+2)%3]-M[1,(i+2)%3]*M[2,(i+1)%3]) for i in range(3)))%p
def adj3(M):
 return np.array([[(-1)**(i+j)*int(M[np.ix_([k for k in range(3) if k!=j],[k for k in range(3) if k!=i])][0,0]*M[np.ix_([k for k in range(3) if k!=j],[k for k in range(3) if k!=i])][1,1]-M[np.ix_([k for k in range(3) if k!=j],[k for k in range(3) if k!=i])][0,1]*M[np.ix_([k for k in range(3) if k!=j],[k for k in range(3) if k!=i])][1,0]) for j in range(3)] for i in range(3)])%p
assert rank(O)==n and rank(OA)<=3*n
M=[];F=[];fs=[];W=[]
for c,k,o in zip(C,K,O):
 m=np.array([k.T@a@k%p for a in A])[:,tri[0],tri[1]].T;f=null(m.T)[:,0]; ff=toF(f);M.append(m);F.append(ff);fs.append(f)
 j=int(np.flatnonzero(c)[0]);W.append(o.reshape(6,21)[j]*pow(int(c[j]),-1,p)%p)
print('marked',n,'normal ranks',[rank(f) for f in F],flush=True)
# Matrix of all cross-product coefficients of 2x2 minors.
W=np.array(W);assert np.array_equal(np.einsum('ij,ik->ijk',C,W).reshape(n,126)%p,O)
a,b=np.array(list(combinations(range(6),2))).T;x,y=np.array(list(combinations(range(21),2))).T
V=[]
for i,j in combinations(range(n),2):V.append(np.outer(C[i,a]*C[j,b]-C[i,b]*C[j,a],W[i,x]*W[j,y]-W[i,y]*W[j,x]).ravel()%p)
G=np.array(V).T; r=rank(G);print('Segre cross-product rank',r,'/',G.shape[1],flush=True)
if r==G.shape[1]:
 _,rows=rref(G.T);Q=G[rows];R,piv=rref(np.column_stack([Q,np.eye(r,dtype=np.int64)]));gi=R[:,r:];assert np.array_equal(Q@gi%p,np.eye(r,dtype=np.int64));np.savez(Path(__file__).with_name(f'segre{n}_cert.npz'),rows=rows,inv=gi,p=p,W=W)
else:print('Segre deficiency',G.shape[1]-r,flush=True)
T=null(O); print('tangent dim',T.shape[1],flush=True)
for t in range(100):
 da=T@rng.integers(0,p,T.shape[1])%p;H=np.zeros_like(A)
 for q,(i,j) in enumerate(sym):H[:,i,j]=H[:,j,i]=da.reshape(6,21)[:,q]
 DC=[];DK=[];DF=[];test=[]
 for c,k,m,f,ff in zip(C,K,M,fs,F):
  D=np.einsum('i,ijk->jk',c,A)%p;e=np.einsum('i,ijk->jk',c,H)%p
  j=int(np.flatnonzero(c)[0]);inds=[i for i in range(6) if i!=j];dc=np.zeros(6,dtype=np.int64);dc[inds]=solve(m[:,inds],-(k.T@e@k%p)[tri]);v=(e+np.einsum('i,ijk->jk',dc,A))%p
  dk=np.column_stack([solve(D,b) for b in (-v@k%p).T]);assert not np.any((D@dk+v@k)%p)
  dm=np.array([(dk.T@a@k+k.T@a@dk+k.T@h@k)%p for a,h in zip(A,H)])[:,tri[0],tri[1]].T
  j=int(np.flatnonzero(f)[0]);inds=[i for i in range(6) if i!=j];df=np.zeros(6,dtype=np.int64);df[inds]=solve(m.T[:,inds],-dm.T@f%p);dF=toF(df)
  deriv=int(np.trace(adj3(ff)@dF))%p
  # direct first-order coefficient via determinant multilinearity
  direct=0
  for j in range(3):
   Q=ff.copy();Q[:,j]=dF[:,j];direct+=det3(Q)
  assert deriv==direct%p
  DC.append(dc);DK.append(dk);DF.append(df);test.append((det3(ff),deriv))
 if all(a or b for a,b in test):break
else:print('FAIL no tangent makes all normal matrices invertible');sys.exit(1)
print('tangent sample',t,'(det F, derivative) =',test,flush=True)
np.savez(Path(__file__).with_name(f'normal{n}_deform.npz'),dA=H,dC=np.array(DC),dK=np.array(DK),df=np.array(DF),F=np.array(F),f=np.array(fs),test=np.array(test),p=p)
print('PASS: all marked normals become nonsingular on a formal deformation; global Segre criterion',r==G.shape[1],flush=True)
