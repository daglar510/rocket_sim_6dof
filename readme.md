# 6-DOF Rocket Simulator & Design Studio

This is an interactive 6-degrees-of-freedom (6-DOF) rocket simulator built in Python. It provides a comprehensive platform for designing a rocket from its core components, defining its propulsion system, and launching it in a 3D environment governed by a high-fidelity physics model.

The primary goal of this project is to serve as a "virtual wind tunnel" and launchpad, allowing users to understand the critical relationship between a rocket's design, its aerodynamic stability, and its resulting flight path.

The application is built using a combination of powerful scientific and graphical libraries:
-   **PyQt5:** For the graphical user interface (GUI), providing interactive sliders, buttons, and layouts.
-   **PyVista:** For high-performance 3D rendering of the rocket, trajectory, and environment.
-   **SciPy:** For the core of the physics engine, utilizing its high-precision, adaptive ordinary differential equation (ODE) solvers.
-   **NumPy:** For all numerical calculations and vector mathematics.

![Current State](./assets/roket6dof.gif)

---

## Key Features

-   **Interactive Rocket Design:**
    -   Adjust sliders to visually and physically change the rocket's dimensions in real-time.
    -   Modify body diameter, body length, nose cone length, and fin geometry.
    -   The rocket's dry mass, center of gravity, center of pressure, and rotational inertia are automatically recalculated based on your design.
-   **Full 6-DOF Physics Engine:**
    -   Simulates both translational motion (position in X, Y, Z) and rotational motion (pitch, yaw, roll).
    -   Uses a high-order adaptive Runge-Kutta solver (`RK45`) for high-precision results.
    -   The simulation automatically and accurately terminates upon ground impact using solver events.
-   **High-Fidelity Aerodynamics & Stability Model:**
    -   **Dynamic Drag:** The drag coefficient (`Cd`) is not a fixed constant. It is calculated dynamically at every time step based on the rocket's current Mach number, modeling the critical transonic drag rise.
    -   **Aerodynamic Stability:** The simulator calculates the rocket's Center of Pressure (CP) and dynamic Center of Gravity (CG). It then uses the interaction between these two points to apply a realistic aerodynamic restoring torque, preventing non-physical behavior and forcing the rocket to fly like a stable vehicle.
-   **Atmospheric Modeling:**
    -   Implements the **1976 U.S. Standard Atmosphere model** to provide realistic air temperature, pressure, density, and speed of sound as a function of altitude. This is crucial for accurate drag and Mach number calculations.
-   **Interactive 3D Visualization:**
    -   A smooth, high-framerate 3D view of the rocket's flight, achieved by using the ODE solver's "dense output" to interpolate the state between solver steps.
    -   Features multiple camera modes: a dynamic "Chase Camera," a fixed "Fit Trajectory" view, and a user-controllable "Free Look" camera.
    -   Includes a visual thrust plume that is active during engine burn and an apogee marker.
-   **Customizable Propulsion & Launch:**
    -   Set the rocket's fuel mass, the engine's thrust, and its fuel efficiency (Specific Impulse, Isp).
    -   The GUI provides an estimated burn time based on your parameters.
    -   Introduce thrust vector misalignments on the X and Y axes to simulate manufacturing imperfections and observe their effect on flight stability.
    -   Set an initial launch pitch angle from the vertical.
-   **Variable Simulation Speed:**
    -   Control the playback speed of the simulation, allowing for real-time, slow-motion, or fast-forward analysis.

---

## The Physics & Engineering Model in Detail

The simulator's realism is derived from the detailed physical models implemented in the `dynamics.py` engine.

### 1. The State Vector

The entire state of the rocket at any given moment is captured in a 13-element state vector `y`:

-   `y[0]`: **Mass (m)** in kg.
-   `y[1:4]`: **Inertial Position (x_N)** as an `[x, y, z]` vector in meters.
-   `y[4:7]`: **Inertial Velocity (v_N)** as an `[vx, vy, vz]` vector in m/s.
-   `y[7:10]`: **Attitude (sigma_BN)** as a 3-element Modified Rodrigues Parameters (MRP) vector.
-   `y[10:13]`: **Angular Velocity (omega_BN)** as a `[wx, wy, wz]` vector in rad/s in the body frame.

### 2. Equations of Motion

The core of the `dynamics` function is to calculate the time derivative of this state vector (`f_x = dy/dt`).

#### Translational Motion (Newton's Second Law)

The rocket's acceleration is governed by the vector sum of all forces acting on it:
`v_dot = F_net / m`

The net force `F_net` is composed of three main components:
1.  **Gravity (`F_g`):** A constant downward force vector `[0, 0, -g0]`.
2.  **Thrust (`F_thrust`):** The thrust vector `T_B` (defined in the rocket's body frame) is rotated into the inertial frame using the current attitude matrix `C_BN`. `Thrust_N = C_BN.T @ T_B`.
3.  **Drag (`F_drag`):** Calculated with the standard drag equation: `Drag = 0.5 * rho * v^2 * Cd * Aref`. The direction is always opposite to the velocity vector relative to the atmosphere (`vatm`).

#### Rotational Motion (Euler's Equation of Motion)

The rocket's angular acceleration is governed by the vector sum of all torques:
`omega_dot = I^-1 * (M_net - omega x (I * omega))`

The net torque `M_net` is composed of two primary sources in this simulation:
1.  **Thrust Torque (`M_thrust`):** Arises if the user sets a non-zero "Thrust X/Y-Align". It's calculated by the cross product of the vector from the CG to the engine (`r_E_COM`) and the thrust vector `T_B`. `M_thrust = r_E_COM x T_B`.
2.  **Aerodynamic Torque (`M_aero`):** The most critical component for stability. This is a restoring torque that tries to align the rocket with its direction of flight. See the detailed breakdown below.

### 3. Key Physical Models & Calculations

#### Atmospheric Model (`get_atmospheric_properties`)
-   **Purpose:** To provide realistic air properties, which are essential for drag calculations.
-   **Implementation:** Follows the 1976 U.S. Standard Atmosphere model for the troposphere (altitudes below 11 km).
-   **Inputs:** Altitude `h`.
-   **Outputs:**
    -   Temperature: `T = T0 - L * h`
    -   Pressure: `P = P0 * (1 - L * h / T0)^(g0 / (R * L))`
    -   Density: `rho = P / (R * T)`
    -   Speed of Sound: `a = sqrt(gamma * R * T)`

#### Mach-Dependent Drag (`get_drag_coefficient`)
-   **Purpose:** To model the significant increase in drag as the rocket approaches and exceeds the speed of sound.
-   **Implementation:** A linear interpolation (`np.interp`) over a lookup table that maps Mach numbers to typical drag coefficients for a model rocket.

#### Aerodynamic Stability Model (`get_aero_torque`)
-   **Purpose:** To ensure the rocket flies realistically and corrects its orientation when disturbed. This is what prevents non-physical "sharp turns."
-   **Implementation:**
    1.  **Angle of Attack (α):** The angle between the rocket's velocity vector relative to the air (`v_atm`) and the rocket's primary axis is calculated using the dot product.
    2.  **Normal Force (`F_normal`):** When α > 0, the air creates a lifting force perpendicular to the rocket's body. This is estimated as `F_normal = q * Aref * C_N_alpha * sin(α)`, where `q` is the dynamic pressure and `C_N_alpha` is the coefficient of normal force (approximated as `2*pi`).
    3.  **Center of Pressure (CP):** The `visualizer` provides a simplified geometric estimation of the CP, which is the point where the normal force acts.
    4.  **Dynamic Center of Gravity (CG):** The CG's position is calculated at every time step, accounting for the shifting mass as propellant is consumed.
    5.  **Restoring Torque:** The normal force acting at the CP creates a torque around the CG. This torque is calculated with the cross product: `M_aero = (r_cp - r_cg) x F_normal`. For a stable rocket, the CP is behind the CG, and this torque will always act to reduce the Angle of Attack to zero.

#### Attitude Representation (`helpers.py`)
-   **Modified Rodrigues Parameters (MRPs):** A three-parameter system for representing 3D rotations. It is computationally efficient and avoids the gimbal lock singularity issues of Euler angles, making it ideal for a 6-DOF simulation. The `helpers.py` file contains the functions for converting between MRPs and Direction Cosine Matrices (`MRP2C`, `C2MRP`), which are used for rotating vectors between the rocket's body frame and the inertial (world) frame.

#### Numerical Integration (`visualizer.py` -> `solve_ivp`)
-   **Solver:** `RK45` (Fehlberg method), an adaptive step-size solver that adjusts its step size to maintain a specified error tolerance.
-   **Dense Output:** By using `dense_output=True`, we don't just get a series of points. We get a continuous function that can be evaluated at any time `t` to get the rocket's state. This is what allows for perfectly smooth animation at a high framerate, independent of the solver's internal time steps.
-   **Event Detection:** The `hit_ground` function is passed to the solver's `events` parameter. This tells the solver to watch for the condition `Z-position <= 0`. When this occurs, the solver automatically halts the integration, ensuring the simulation ends precisely upon impact.

---

## Project Structure

-   `visualizer.py`: The main entry point for the application. Contains all GUI code, 3D scene setup, user interaction logic, and the animation loop.
-   `dynamics.py`: The "physics brain" of the simulator. Contains the core `dynamics` function, atmospheric model, drag model, and aerodynamic torque calculations.
-   `helpers.py`: Utility functions for attitude mathematics (MRPs, DCMs, etc.).
-   `requirements.txt`: A list of necessary Python packages.
-   `main.py`: A legacy file for basic plotting, now superseded by `visualizer.py`.

---

## Setup and Installation

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/daglar510/your-repo-name.git
    cd your-repo-name
    ```
2.  **Create and Activate a Virtual Environment:**
    ```bash
    # Create
    python -m venv .venv
    # Activate on Windows
    .\.venv\Scripts\activate
    # Activate on macOS/Linux
    source .venv/bin/activate
    ```
3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
4.  **Run the Simulator:**
    ```bash
    python visualizer.py
    ```

---

## How to Use the Simulator
![Current State](./assets/preview1.png)
The interface is divided into the control panel on the left and the 3D simulation view on the right.

1.  **Rocket Design Studio:**
    -   Use the sliders to design your rocket. The 3D model will update in real-time.
    -   The "Est. Dry Mass" updates automatically based on your design.
2.  **Propulsion System:**
    -   Set fuel mass, engine thrust, and specific impulse.
    -   "Thrust X/Y-Align" sliders introduce torque, simulating an imperfectly aligned engine.
    -   The "Est. Burn Time" gives feedback on how long your engine will fire.
3.  **Simulation & Launch Control:**
    -   **Launch Pitch:** Set an initial angle for the rocket.
    -   **Simulation Speed:** Control animation playback speed. `1.0x` is real-time.
    -   **Camera Mode:**
        -   `Chase Cam`: The camera follows the rocket.
        -   `Fit Trajectory`: The camera zooms to show the entire flight path.
        -   `Free Look`: The camera is unlocked for manual control (Pan: Middle-click, Zoom: Right-click/Scroll, Rotate: Left-click).
    -   **Run Simulation:** Starts the launch.
    -   **Reset:** Resets the rocket to the launchpad.