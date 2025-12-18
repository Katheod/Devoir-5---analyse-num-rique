import numpy as np
from sympy import symbols, diff
"""
x(t) = quelques chose en t ex np.linespace(0, T, 200)
"""

g = 9.8
k = [0,0,1]
m = 1.0
mu = 2.0

def vecteurUnitaire(S):
    x1, x2 = symbols('x1 x2')
    d_dx1 = diff(S, x1)
    d_dx2 = diff(S, x2)
    N = np.array([-(d_dx1), -(d_dx2), 1])
    return N / np.linalg.norm(N)

def force(S):
    n = vecteurUnitaire(S)
    fn = m*g*n[2]*n
    #ff = (-mu) *m*g*n[2] *np.linalg.norm[x]

x1 = 20
x2 = 0
S = ((x1 - 10)**2)/125 + ((x2 - 5)**2)/125 -1

print(vecteurUnitaire(S))
