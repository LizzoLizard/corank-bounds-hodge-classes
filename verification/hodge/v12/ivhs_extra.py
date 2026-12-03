import numpy as np
import sys
from itertools import product, combinations_with_replacement
from pathlib import Path
w=np.load(Path(sys.argv[1]))
p=int(w['p']); A=w['A']; O=w['OS']; kmark=len(O)
J=[]
for i,j in product(range(6),repeat=2):
 for axis in range(3):
  a=np.zeros_like(A)
  if axis==0:a[i,:,:]=A[j,:,:]
  if axis==1:a[:,i,:]=A[:,j,:]
  if axis==2:a[:,:,i]=A[:,:,j]
  J.append(a.ravel())
J=np.array(J)%p
sym=[(c,i,j) for c in range(6) for i in range(6) for j in range(i,6)]
alt=[(c,i,j) for c in range(6) for i in range(6) for j in range(i+1,6)]
JA=np.array([[(a.reshape(6,6,6)[c,i,j]-a.reshape(6,6,6)[c,j,i])%p for c,i,j in alt] for a in J])
def null(M):
 M=M.copy()%p; m,n=M.shape;k=0; piv=[]
 for j in range(n):
  ids=np.flatnonzero(M[k:,j]);
  if not len(ids):continue
  z=k+ids[0];M[[k,z]]=M[[z,k]];M[k]=M[k]*pow(int(M[k,j]),-1,p)%p
  f=M[:,j].copy();f[k]=0;M=(M-f[:,None]*M[k])%p;piv.append(j);k+=1
  if k==m:break
 free=[j for j in range(n) if j not in piv];N=np.zeros((len(free),n),dtype=np.int64);N[:,free]=np.eye(len(free),dtype=np.int64);N[:,piv]=-M[:k,free].T%p
 return N,k
NA,ra=null(JA);_,rj=null(J)
print('J1 rank',rj,'anti rank',ra,'anti dual dim',len(NA),flush=True)
D=np.zeros((kmark+len(NA),216),dtype=np.int64); idx=lambda c,i,j:36*c+6*i+j
for j,(c,u,v) in enumerate(sym):
 D[:kmark,idx(c,u,v)]=O[:,j]* (1 if u==v else pow(2,-1,p))%p
 D[:kmark,idx(c,v,u)]=D[:kmark,idx(c,u,v)]
for j,(c,u,v) in enumerate(alt):
 D[kmark:,idx(c,u,v)]=NA[:,j];D[kmark:,idx(c,v,u)]=-NA[:,j]%p
assert not np.any(J@D.T%p)
print('quotient coordinates',D.shape,flush=True)
mons=list(product(range(6),repeat=3)); pairs=[]; seen={}
for i,j in combinations_with_replacement(range(216),2):
 key=tuple(tuple(sorted((a,b))) for a,b in zip(mons[i],mons[j]))
 if key in seen:pairs.append((i,j,*seen[key]))
 else:seen[key]=(i,j)
print('Segre quadratic relations',len(pairs),'S2 monomials',len(seen),flush=True)
def md(M):
 return M % p
def rr(M,ret=False):
 M=M.copy().astype(np.int64); m,n=M.shape;k=j=0; piv=[]
 while j<n and k<m:
  start=k; end=min(j+64,n); L=np.zeros((m,64),dtype=np.int64)
  while j<end and k<m:
   ids=np.flatnonzero(M[k:,j]);
   if not len(ids):j+=1;continue
   z=k+ids[0];M[[k,z]]=M[[z,k]];L[[k,z]]=L[[z,k]]
   r=k-start
   if r:M[k,end:]=md(M[k,end:]-L[k,:r]@M[start:k,end:])
   inv=pow(int(M[k,j]),-1,p);M[k,j:]=md(M[k,j:]*inv)
   fac=M[k+1:,j].copy();L[k+1:,r]=fac
   M[k+1:,j:end]=md(M[k+1:,j:end]-fac[:,None]*M[k,j:end])
   piv.append(j);k+=1;j+=1
  if k>start and end<n:M[k:,end:]=md(M[k:,end:]-L[k:,:k-start]@M[start:k,end:])
  if start//256!=k//256:print('rank progress',k,'col',j,flush=True)
 if not ret:return k
 free=[i for i in range(n) if i not in piv];N=np.zeros((n,len(free)),dtype=np.int64);N[free,:]=np.eye(len(free))
 for r,j in reversed(list(enumerate(piv))):N[j]=md(-M[r,j+1:]@N[j+1:])
 return k,N.astype(np.int64)
# check blocked elimination against simple rank on random small cases, incl deficient
rng=np.random.default_rng(20261126)
for n in [10,35,70]:
 M=rng.integers(0,p,(n+5,n)); M[:,2]=M[:,1]; assert rr(M)==null(M)[1]
print('rank self checks passed',flush=True)
pairs=np.array(pairs); rng.shuffle(pairs)
for parity in [1,0]:
 ij=np.array([(i,j) for i,j in combinations_with_replacement(range(D.shape[0]),2) if (int(i>=kmark)+int(j>=kmark))%2==parity])
 print('parity',parity,'columns',len(ij),flush=True)
 V=D.T;i,j=ij.T
 def rel(P):
  a,b,c,d=P.T
  def prod(a,b):
   W=V[a[:,None],i]*V[b[:,None],j]; W+= (i!=j)*(V[a[:,None],j]*V[b[:,None],i]);return W
  return (prod(a,b)-prod(c,d))%p
 count=3*len(ij); M=rel(pairs[:count]);r,N=rr(M,True)
 assert not np.any(M@N%p)
 print('sample rank',r,'sample quotient',N.shape[1],flush=True)
 # apply all remaining relations to the small verified kernel
 R=np.concatenate([rel(pairs[j:j+256])@N%p for j in range(count,len(pairs),256)],axis=0)
 N2,add=null(R); N=N@N2.T%p
 print('FINAL parity',parity,'rank',r+add,'quotient',N.shape[1],flush=True)
 assert not np.any(np.concatenate([rel(pairs[j:j+128])@N%p for j in range(0,len(pairs),128)],axis=0))
 np.savez(Path(sys.argv[1]).with_name(f'ivhs{kmark}_parity{parity}.npz'),N=N,ij=ij,D=D,p=p,rank=r+add)
 if parity==0:
  print('diagonal marked coordinate rank',null(N[np.array([i==j and i<kmark for i,j in ij])])[1],flush=True)
  for a in range(kmark):
   rows=np.array([a in z for z in ij]);print('one removed',a,'quotient',N.shape[1]-null(N[rows])[1],flush=True)
