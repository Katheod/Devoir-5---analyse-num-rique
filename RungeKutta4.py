import numpy as np

def RungeKutta4(f, t0, y0, h, N):
    t = np.zeros(N+1) # Vecteur temps de taille N+1
    iterations = np.zeros((len(y0), N+1)) # Colonne de taille len(y0) et ligne de taille N+1

    t[0] = t0
    iterations[:, 0] = y0 # Associer y0 à [0, 0]
    
    for i in range(N):
        t_i = t[i]
        y_i = iterations[:, i] # Associer y_i à la première ligne de la i^ième colonne de la matrice

        k1 = h*f(t_i, y_i)
        k2 = h*f(t_i + h/2, y_i + k1/2)
        k3 = h*f(t_i + h/2, y_i + k2/2)
        k4 = h*f(t_i + h, y_i + k3)
        
        t[i + 1] = t_i + h
        iterations[:, i + 1] = y_i + (1/6) * (k1 + 2*k2 + 2*k3 + k4)
    
    return t, iterations