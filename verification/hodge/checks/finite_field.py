"""Modular row operations extracted from the V12 source bundle."""
import numpy as np

p = 101

def rref(M):
 a=np.array(M,dtype=np.int64)%p; m,n=a.shape;k=0; piv=[]
 for j in range(n):
  ids=np.flatnonzero(a[k:,j]);
  if not len(ids):continue
  z=k+int(ids[0]);a[[k,z]]=a[[z,k]];a[k]=a[k]*pow(int(a[k,j]),-1,p)%p
  f=a[:,j].copy();f[k]=0;a=(a-f[:,None]*a[k])%p;piv.append(j);k+=1
  if k==m:break
 return a,piv
def null(a):
 r,piv=rref(a);n=r.shape[1];free=[j for j in range(n) if j not in piv];out=np.zeros((n,len(free)),dtype=np.int64);out[free,:]=np.eye(len(free),dtype=np.int64);out[piv,:]=-r[:len(piv),free]%p;return out
def rank(a):return len(rref(a)[1])
