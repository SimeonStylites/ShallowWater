import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

g = 1.0
nx = 2048
x = np.linspace(0,1,nx+1) # nx cells, nx+1 points
dx = x[1]-x[0]

#Initial conditions
def bump_with_flow(x):
    bump = 0.1 * np.exp(-((x - 0.5)/0.05)**2)
    h = 1.0 + bump
    u = 0.2 * np.exp(-((x - 0.5)/0.08)**2)
    
    return h, u

h, u = bump_with_flow(x)

c = np.sqrt(g * h.max())  #wave velocity
dt = 0.5 * dx / c

total_time = 4.0
num_steps = int(total_time / dt)
save_every = 20   #save every 20th step
num_saved = num_steps // save_every

#Arrays for data
h_history = np.zeros((num_saved+1, nx+1))
u_history = np.zeros((num_saved+1, nx+1))

def lax_friedrichs_step(h,u,dx,dt,g):
    p = h*u
    q = h*u**2+g*h**2/2.0

    h_p = np.roll(h,-1)
    h_m = np.roll(h,1)
    p_p = np.roll(p,-1)
    p_m = np.roll(p,1)
    q_p = np.roll(q,-1)
    q_m = np.roll(q,1)

    h_new = 0.5*(h_m+h_p)-dt/(2*dx)*(p_p-p_m)
    p_new = 0.5*(p_m+p_p)-dt/(2*dx)*(q_p-q_m)

    u_new = p_new/h_new

    return h_new, u_new

#Calculating and saving
for step in range(num_steps):
    h,u = lax_friedrichs_step(h,u,dx,dt,g)
    if step%save_every==0:
        h_history[step//save_every] = h
        u_history[step//save_every] = u

fig,axes = plt.subplots(figsize = (10, 6))
axes.set_ylim(0,1.2)
#Surface
line, = axes.plot(x,h_history[0])
#Flow
nh_arrows = 16
nv_arrows = 6
x_arr = np.linspace(0,1,nh_arrows+1)
y_arr = np.linspace(0,1,nv_arrows+1)
Xarr, Yarr = np.meshgrid(x_arr,y_arr)
u_arr = 0.4 * np.exp(-((Xarr - 0.5)/0.08)**2)
v_arr = np.zeros_like(u_arr)
quiver = axes.quiver(Xarr,Yarr,u_arr,v_arr,
                     color='blue', scale=15,
                     width=0.003, headwidth=3)

def init():
    line.set_data(x,h_history[0])
    return line,

def update(frame):
    line.set_data(x,h_history[frame])
    for i in range(nh_arrows+1):
        for j in range(nv_arrows+1):
            u_arr[j][i] = u_history[frame][i*nx//nh_arrows]
    quiver.set_UVC(u_arr, v_arr)
    return line, quiver

ani = FuncAnimation(fig, update, frames=200,
                    init_func = init, interval=50, blit=False)

plt.show()
