import numpy as np

def RungeKutta4(f, y0, t0, h, N):
    t = np.ndarray([t0])
    iterations = np.ndarray([y0])
    tn = t0
    yn = y0
    for _ in range(N):
        k1 = f(tn, yn)
        k2 = f(tn + h / 2, yn + h / 2 * k1)
        k3 = f(tn + h / 2, yn + h / 2 * k2)
        k4 = f(tn + h, yn + h * k3)

        # Update y et t
        yn = yn + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        tn = tn + h
        t.append(tn)
        iterations.append(yn)

    return t, iterations