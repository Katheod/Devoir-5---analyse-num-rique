import numpy as np
from RungeKutta4 import RungeKutta4
from NewtonModifiee import NewtonModifiee
 
# QUESTION 2A)

g = 9.81          # gravité
mu = 0.25         # coefficient de frottement

def s(x1, x2): # Surface du terrain de golf.
    return ((x1 - 10.0)**2)/125.0 + ((x2 - 5.0)**2)/125.0 - 1.0

def N_vec(Y1, Y2): # Gradient de la surface au point (x1,x2) = (Y1,Y2).
    Nx = 2.0 * (Y1 - 10.0) / 125.0  # Selon le manuel à la page 418, les dérivées partielles sont négatives
    Ny = 2.0 * (Y2 - 5.0) / 125.0
    Nz = 1.0
    return np.array([-Nx, -Ny, Nz])

def n_unit(Y1, Y2): # Vecteur normal unitaire.
    N = N_vec(Y1, Y2)
    normN = np.linalg.norm(N)
    return N / normN

def x3_dot(Y1, Y2, Y3, Y4): # x3'(tau) = 2/125 * ((Y1-10)Y3 + (Y2-5)Y4).
    return (2.0 / 125.0) * ((Y1 - 10.0) * Y3 + (Y2 - 5.0) * Y4)

def f_tau(tau, Y):
    """
    Système en tau :
    Y = [Y1, Y2, Y3, Y4, Y5]^T
    """
    Y1, Y2, Y3, Y4, Y5 = Y

    # normale unitaire
    n1, n2, n3 = n_unit(Y1, Y2)

    # composantes de vitesse tangente + verticale
    vz = x3_dot(Y1, Y2, Y3, Y4)
    v_norm = np.sqrt(Y3**2 + Y4**2 + vz**2)

    if v_norm == 0.0: # Empêcher la division par zéro
        fricX = 0.0
        fricY = 0.0
    else:
        fricX = mu * g * n3 * Y3 / v_norm
        fricY = mu * g * n3 * Y4 / v_norm

    dY1 = Y3 * Y5
    dY2 = Y4 * Y5
    dY3 = (g * n3 * n1 - fricX) * Y5
    dY4 = (g * n3 * n2 - fricY) * Y5
    dY5 = 0.0

    return np.array([dY1, dY2, dY3, dY4, dY5])

def fonction_racine(x):
    """
    x = [a, b, T]
    R(a,b,T) = [Y1(1)-20, Y2(1), Y3(1)^2 + Y4(1)^2 + x3_dot(1)^2]
    (ici x3_dot(1) est évalué avec Y1(1),Y2(1),Y3(1),Y4(1))
    """
    a, b, T = x

    # paramètres RK4
    h_rk4 = 1e-2
    N = 100

    # conditions initiales à tau=0
    Y0 = np.array([0.0, 0.0, a, b, T])


    tau0 = 0.0
    t_vec, iterations = RungeKutta4(f_tau, tau0, Y0, h_rk4, N)

    Y_final = iterations[:, -1]
    Y1_fin, Y2_fin, Y3_fin, Y4_fin, _ = Y_final

    R1 = Y1_fin - 20.0
    R2 = Y2_fin - 0.0

    vz_final = x3_dot(Y1_fin, Y2_fin, Y3_fin, Y4_fin) # x3_dot à tau=1 avec les valeurs finales

    R3 = Y3_fin**2 + Y4_fin**2 + vz_final**2

    return np.array([R1, R2, R3])


h_newton = 1e-10
nmax = 20
tolr = 1e-3

# Valeurs de première itération
x0 = np.array([5.0, 5.0, 3.0]).T

iterations = NewtonModifiee(fonction_racine, h_newton, x0, nmax, tolr)
sol = iterations[:, -1]
a_sol, b_sol, T_sol = sol
print("a =", a_sol)
print("b =", b_sol)
print("T =", T_sol)



# QUESTION 2B)



#Position initiale
h_rk4 = 1e-2
N = 100

Y0 = np.array([0.0, 0.0, a_sol, b_sol, T_sol])
tau0 = 0.0

tau_vec, Y_all = RungeKutta4(f_tau, tau0, Y0, h_rk4, N)

# Positions de la balle dans le plan (x1,x2)
X1 = Y_all[0, :]   # Y1(tau)
X2 = Y_all[1, :]   # Y2(tau)

# Hauteur de la balle (x3)
X3 = ((X1 - 10.0)**2)/125.0 + ((X2 - 5.0)**2)/125.0 - 1.0

print(f"La position initiale de la balle est : \n")
print(f"x={X1}\n")
print(f"y={X2}\n")
print(f"z={X3}\n")



#QUESTION 2C)



import matplotlib.pyplot as plt

h_newton = 1e-10
nmax = 20
tolr = 1e-3


Y1 = Y_all[0, :]   # x1
Y2 = Y_all[1, :]   # x2
# surface : x3 = s(x1,x2)
X3_traj = ((Y1 - 10.0)**2)/125.0 + ((Y2 - 5.0)**2)/125.0 - 1.0

# Création d’un maillage (x1,x2) pour tracer la surface x3 = s(x1,x2)
# Remplace les bornes par celles de la figure du livre 
x1_min, x1_max = 0.0, 25.0    
x2_min, x2_max = -4.0, 4.0    
nx, ny = 20, 20              # densité du maillage

X1_grid = np.linspace(x1_min, x1_max, nx)
X2_grid = np.linspace(x2_min, x2_max, ny)
X1_mesh, X2_mesh = np.meshgrid(X1_grid, X2_grid)

X3_mesh = ((X1_mesh - 10.0)**2)/125.0 + ((X2_mesh - 5.0)**2)/125.0 - 1.0

# Figure 3D : surface + trajectoire
fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")

# surface
ax.plot_surface(X1_mesh, X2_mesh, X3_mesh,
                cmap="viridis", alpha=0.6, edgecolor="none")

# trajectoire de la balle
ax.plot(Y1, Y2, X3_traj, color="red", linewidth=2, label="Trajectoire")

ax.set_xlabel("x1 (m)")
ax.set_ylabel("x2 (m)")
ax.set_zlabel("x3 (m)")
ax.set_title("Trajectoire de la balle sur la surface")

ax.legend()
# ajuster les limites pour correspondre à la figure du livre
ax.set_xlim(x1_min, x1_max)
ax.set_ylim(x2_min, x2_max)

plt.tight_layout()
plt.show()
