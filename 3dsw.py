import numpy as np
import matplotlib.pyplot as plt
#for animation
from matplotlib.animation import FuncAnimation
#for 3d
from mpl_toolkits.mplot3d import Axes3D

g = 1.0
nx = 256
ny = 256
x = np.linspace(0,1,nx+1) # nx cells, nx+1 points
y = np.linspace(0,1,ny+1) # nx cells, nx+1 points
dx = x[1]-x[0]
dy = y[1]-y[0]
X,Y =np.meshgrid(x,y)

#Initial conditions
def bump(X,Y):
    bump = 0.1 * np.exp(-((X - 0.5)/0.05)**2-((Y-0.5)/0.05)**2)
    h = 1.0 + bump
    u = np.zeros_like(X)
    v = np.zeros_like(X)
    return h,u,v

h,u,v = bump(X,Y)

c = np.sqrt(g * h.max())  #wave velocity
dt = 0.5 * dx / c #estimating dt

fig = plt.figure(figsize=(10, 8))
#for 3d
ax = fig.add_subplot(111, projection='3d')

#Lax Friedrichs method
def lax_friedrichs_2d(h,u,v,dx,dy,dt,g):
    #dU/dt+dF/dx+dG/dy=0  U=(h,hu,hv)
    U1 = h
    U2 = h*u
    U3 = h*v
    F1 = h*u
    F2 = h*u**2+0.5*g*h**2
    F3 = h*u*v
    G1 = h*v
    G2 = h*u*v
    G3 = h*v**2+0.5*g*h**2
    #Calculating
    U1avg = 0.25*(np.roll(U1,1,axis=0) + np.roll(U1,-1,axis=0) + 
                  np.roll(U1,1,axis=1) + np.roll(U1,-1,axis=1))
    U1new = U1avg - dt/(2*dx)*(np.roll(F1,-1,axis=0) - np.roll(F1,1,axis=0)) \
                  - dt/(2*dy)*(np.roll(G1,-1,axis=1) - np.roll(G1,1,axis=1))
    U2avg = 0.25*(np.roll(U2,1,axis=0) + np.roll(U2,-1,axis=0) + 
                  np.roll(U2,1,axis=1) + np.roll(U2,-1,axis=1))
    U2new = U2avg - dt/(2*dx)*(np.roll(F2,-1,axis=0) - np.roll(F2,1,axis=0)) \
                  - dt/(2*dy)*(np.roll(G2,-1,axis=1) - np.roll(G2,1,axis=1))
    U3avg = 0.25*(np.roll(U3,1,axis=0) + np.roll(U3,-1,axis=0) + 
                  np.roll(U3,1,axis=1) + np.roll(U3,-1,axis=1))
    U3new = U3avg - dt/(2*dx)*(np.roll(F3,-1,axis=0) - np.roll(F3,1,axis=0)) \
                  - dt/(2*dy)*(np.roll(G3,-1,axis=1) - np.roll(G3,1,axis=1))
    return U1new, U2new/U1new, U3new/U1new

#Modelling time
total_time = 2.0
num_steps = int(total_time / dt)
save_every = 5   #save every i-th step
num_saved = num_steps // save_every
#Arrays for data
h_history = np.zeros((num_saved+1, nx+1, ny+1))
u_history = np.zeros((num_saved+1, nx+1, ny+1))
v_history = np.zeros((num_saved+1, nx+1, ny+1))

#Calculating and saving
for step in range(num_steps):
    h,u,v = lax_friedrichs_2d(h,u,v,dx,dy,dt,g)
    if step%save_every==0:
        h_history[step//save_every] = h
        u_history[step//save_every] = u
        v_history[step//save_every] = v

def init():
    ax.set_zlim3d(0.0, 1.2)
    surf = ax.plot_surface(X,Y,h_history[0], cmap='viridis')
    return surf,

def update(frame):
    ax.clear()
    ax.set_zlim3d(0.0, 1.2)
    surf = ax.plot_surface(X,Y,h_history[frame], cmap='viridis')
    return surf,

ani = FuncAnimation(fig, update, frames=200,
                    init_func = init, interval=50, blit=False)

plt.show()
