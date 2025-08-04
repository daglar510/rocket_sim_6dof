# dynamics.py

import numpy as np
from helpers import skew, MRP2C

def get_atmospheric_properties(altitude):
    altitude = max(0, altitude)
    if altitude > 11000: return 216.65, 22632, 0.3639, 295.07
    T0, P0, R, g0, L, gamma = 288.15, 101325, 287.058, 9.80665, 0.0065, 1.4
    T = T0 - L * altitude
    P = P0 * (1 - L * altitude / T0)**(g0 / (R * L))
    rho = P / (R * T)
    speed_of_sound = np.sqrt(gamma * R * T)
    return T, P, rho, speed_of_sound

def get_drag_coefficient(mach_number):
    mach_points = [0.0, 0.7, 0.9, 1.05, 1.5, 3.0]
    cd_points   = [0.3, 0.32, 0.5, 0.75, 0.6, 0.45]
    return np.interp(mach_number, mach_points, cd_points)

# --- REALISM UPGRADE: Function to calculate aerodynamic forces and torques ---
def get_aero_torque(x_N, v_N, C_BN, p):
    altitude = x_N[2]
    _, _, rho, _ = get_atmospheric_properties(altitude)
    
    # Air velocity relative to inertial frame
    omega_E = np.array([0, 0, 7.29211505392569e-05])
    v_air = np.dot(skew(omega_E), x_N) 
    
    # Rocket velocity relative to atmosphere
    v_atm = v_N - v_air
    v_mag = np.linalg.norm(v_atm) + 1e-12
    v_hat_N = v_atm / v_mag

    # Rocket's pointing direction (body z-axis in inertial frame)
    body_z_axis_B = np.array([0, 0, 1])
    body_z_axis_N = C_BN.T @ body_z_axis_B

    # Angle of Attack (alpha)
    dot_prod = np.dot(body_z_axis_N, v_hat_N)
    alpha = np.arccos(np.clip(dot_prod, -1.0, 1.0))

    # If alpha is very small, there's no torque
    if np.abs(alpha) < 1e-6:
        return np.zeros(3)

    # Calculate dynamic pressure
    q = 0.5 * rho * v_mag**2
    
    # Normal Force (perpendicular to rocket body)
    # C_N_alpha is the coefficient of normal force change with alpha. 2*pi is a common estimate.
    C_N_alpha = 2 * np.pi
    F_normal = q * p['Aref'] * C_N_alpha * np.sin(alpha)

    # Direction of the normal force
    normal_force_dir_N = np.cross(np.cross(body_z_axis_N, v_hat_N), body_z_axis_N)
    normal_force_dir_N /= np.linalg.norm(normal_force_dir_N) + 1e-12

    # Calculate dynamic CG position
    propellant_mass = max(0, p['m_wet'] - p['m_dry'])
    current_mass = p['m_dry'] + propellant_mass
    cg_z = (p['cg_dry_z'] * p['m_dry'] + p['cg_prop_z'] * propellant_mass) / current_mass

    # Vector from CG to CP (in body frame)
    cp_cg_vector_B = np.array([0, 0, p['cp_z'] - cg_z])

    # Aerodynamic Torque in body frame
    # The torque is created by the normal force acting at the CP
    force_vec_B = C_BN @ (F_normal * normal_force_dir_N)
    M_aero = np.cross(cp_cg_vector_B, force_vec_B)

    return M_aero

def dynamics(t, state_in, p):
    m = state_in[0]
    x_N, v_N, sigma_BN, omega_BN = state_in[1:4], state_in[4:7], state_in[7:10], state_in[10:13]

    if m <= p['m_dry']:
       current_mdot, current_T_B = 0.0, np.array([0, 0, 0])
    else:
       current_mdot, current_T_B = p['mdot'], p['T_B']

    propellant_mass = m - p['m_dry']
    body_r = p['veh_r']
    I_prop_roll = 0.5 * propellant_mass * body_r**2
    I_prop_pitch = (1/12) * propellant_mass * (3*body_r**2 + (p['veh_h']/2)**2) + propellant_mass * (p['cg_prop_z'])**2
    Ic = np.diag([p['I_dry_pitch_yaw'] + I_prop_pitch, p['I_dry_pitch_yaw'] + I_prop_pitch, p['I_dry_roll'] + I_prop_roll])

    m_dot = -current_mdot
    x_dot = v_N

    temp, pressure, rho, speed_of_sound = get_atmospheric_properties(x_N[2])
    vatm = v_N - np.dot(skew(np.array([0, 0, 7.29e-5])), x_N)
    v_mag = np.linalg.norm(vatm) + 1e-12
    mach_number = v_mag / speed_of_sound
    current_cd = get_drag_coefficient(mach_number)

    a_drag = -(0.5 * rho * v_mag * vatm * current_cd * p['Aref']) / m

    C_BN = MRP2C(sigma_BN)
    Thrust_N = C_BN.T @ current_T_B
    g_vec = np.array([0, 0, -p['g0']])
    v_dot = g_vec + (Thrust_N / m) + a_drag

    B_sigma = 0.25 * ((1 - np.dot(sigma_BN, sigma_BN)) * np.eye(3) + 2 * skew(sigma_BN) + 2 * np.outer(sigma_BN, sigma_BN))
    sigma_dot = np.dot(B_sigma, omega_BN)

    # --- REALISM UPGRADE: Add Aerodynamic Torque ---
    M_aero_B = get_aero_torque(x_N, v_N, C_BN, p)
    M_thrust_B = np.dot(skew(p['r_E_COM']), current_T_B)
    M_total_B = M_thrust_B + M_aero_B + p['L']
    
    omega_dot = np.linalg.solve(Ic, M_total_B - np.cross(omega_BN, Ic @ omega_BN))

    f_x = np.concatenate(([m_dot], x_dot, v_dot, sigma_dot, omega_dot))
    return f_x

def hit_ground(t, y, p):
    if t < 0.1: return 1
    return y[3]
hit_ground.terminal = True
hit_ground.direction = -1