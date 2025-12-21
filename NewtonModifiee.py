import numpy as np

def NewtonModifiee(fonction_racine, h, x0, nmax, tolr):
    n = len(x0)
    iterations = np.zeros((n, nmax + 1))
    iterations[:, 0] = x0 # Associer x0 à la première colonne de la matrice
    
    for i in range(nmax):
        x_i = iterations[:, i]
        f_i = fonction_racine(x_i)
        
        J = np.zeros((n, n))
        
        matrixNulle = True
        for j in range(n):
            v = np.zeros(n)
            v[j] = h
            print(fonction_racine(x_i + v) - f_i)
            matrixNulle = True          

            J[:, j] = (fonction_racine(x_i + v) - f_i) / h

            #delta_x = np.linalg.solve(J, -f_i)
            delta_x = -np.linalg.pinv(J) @ f_k
        
        if matrixNulle:
            x_new = x_i + delta_x
            iterations[:, i + 1] = x_new
            
            # Test de convergence
            if np.all(abs(delta_x) / abs(x_new)) < tolr:
                return iterations[:, :i+2]
    
    return iterations
