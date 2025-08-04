import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Import your custom dynamics function
from dynamics import dynamics

# --- Simulation Setup ---
m_dry = 90.7 / 2
m_wet = 90.7 + m_dry
Thrust_mag = 4448.2216
g0 = 9.81
veh_r = 0.3  # vehicle radius
veh_h = 1  # vehicle height

# Time vector
dt = 0.1
T = 200
t_span = [0, T]
t_eval = np.arange(0, T, dt)

# --- Parameters Dictionary (p) ---
# This dictionary gets passed to the dynamics function
p = {
    'g': np.array([0, 0, -g0]),
    'mdot': Thrust_mag / (g0 * 205),
    'T_B': np.array([0, 0, Thrust_mag]),
    'r_E_COM': np.array([0, 0, -veh_h / 2]),
    'Cd': 0.75,
    'Aref': np.pi * (0.1588**2),
    'L': np.zeros(3),  # External torques, initially zero
    # Pass constants needed inside dynamics
    'm_dry': m_dry,
    'veh_h': veh_h,
    'veh_r': veh_r,
}

# --- Initial Conditions ---
# state = [m, x, y, z, vx, vy, vz, s1, s2, s3, w1, w2, w3]
initial_state = np.zeros(13)
initial_state[0] = m_wet
# initial_state[1:4] = [0, 0, 0]  (Position)
# initial_state[4:7] = [0, 0, 0]  (Velocity)
initial_state[7:10] = np.array([0, 0, 0]) # (MRP sigma_BN)
# initial_state[10:13] = [0, 0, 0] (Angular Velocity)

# --- Run the Simulation ---
print("Starting simulation...")
sol = solve_ivp(
    fun=lambda t, y: dynamics(t, y, p),
    t_span=t_span,
    y0=initial_state,
    t_eval=t_eval,
    method='RK45',  # 'RK45' is a good general-purpose choice
    dense_output=True
)
print("Simulation complete.")

# --- Post-Processing and Plotting ---
# Extract results
t = sol.t
m, x_N, v_N = sol.y[0, :], sol.y[1:4, :], sol.y[4:7, :]
sigma_BN, omega_BN = sol.y[7:10, :], sol.y[10:13, :]

# Plotting
plt.figure(figsize=(12, 10))

plt.subplot(3, 1, 1)
plt.plot(t, x_N[2, :])
plt.title('Z position (Altitude) vs. Time')
plt.ylabel('Altitude (m)')
plt.grid(True)

plt.subplot(3, 1, 2)
plt.plot(t, v_N[2, :])
plt.title('Z velocity vs. Time')
plt.ylabel('Velocity (m/s)')
plt.grid(True)

plt.subplot(3, 1, 3)
plt.plot(t, m)
plt.title('Mass vs. Time')
plt.ylabel('Mass (kg)')
plt.xlabel('Time (s)')
plt.grid(True)

plt.tight_layout()
plt.show()

# --- Print Key Metrics ---
apogee_m = np.max(x_N[2, :])
max_v_mps = np.max(v_N[2, :])

print(f"\nApogee: {apogee_m / 1000:.2f} km")
print(f"Max Velocity: {max_v_mps * 2.23694:.2f} mph")