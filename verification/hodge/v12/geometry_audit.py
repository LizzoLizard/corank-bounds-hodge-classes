"""Exact arithmetic checks for the fourfold Gram and Cayley calculations."""
from itertools import product
import sympy as s

G=s.Matrix([[6,15,20],[15,20,15],[20,15,6]])
v=s.Matrix([0,0,1]);a=G.inv()*v
assert a==s.Matrix([5,-6,3])/28
assert (v.T*a)[0]==s.Rational(3,28)
print('ambient projection:',list(a),'ambient determinant:',G.det())
for k in (1,18,19,22,23,55,56,57):
 H=s.ones(k);M=4704*s.eye(k)-84*H
 # Schur complement of ambient classes and disjoint exceptional plane pairing.
 V=v*s.ones(1,k);Q=28**2*(6*s.eye(k)-V.T*G.inv()*V)
 assert Q==M
 eig=4704-84*k
 assert (s.ones(1,k)*M*s.ones(k,1))[0]==84*k*(56-k)
 print('k',k,'primitive eigenvalues',4704,eig,'sum square',84*k*(56-k))
# Z is the common Cayley hypersurface in (P5)^3. [Z]=[P4][P5]^2+L^5[X].
ambient=sum(a+b+c==7 for a,b,c in product(range(6),repeat=3))
base=sum(a+b+j==7 for a,b,j in product(range(6),range(6),range(5)))
assert (ambient,base,714+base,714+base-ambient)==(27,24,738,711)
print('Cayley H14: ambient',ambient,'base shift',base,'total',714+base,'variable',714+base-ambient)
# Chern number of the normal bundle of P2 fiber of Y -> D: c(N)=(1+H)^(-3).
x=s.symbols('x');assert s.series((1+x)**-3,x,0,3).removeO()==1-3*x+6*x*x
print('plane self-intersection 6; Gysin pull-push scalar (-1)^5 = -1')
