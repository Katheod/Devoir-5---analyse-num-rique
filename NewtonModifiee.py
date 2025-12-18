import numpy as np

def NewtonModifiee(fonction_racine, h, x0, nmax, tolr):
    iterations = []
    x = x0
    for _ in range(nmax):
        f_x = fonction_racine(x)
        df_x = (fonction_racine(x + h) - fonction_racine(x)) / h
        if abs(df_x) < tolr:
            break
        x_new = x - f_x / df_x
        iterations.append(x_new)
        if abs(x_new - x) < tolr:
            break
        x = x_new
    return iterations