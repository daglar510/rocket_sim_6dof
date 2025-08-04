# visualizer.py

import sys
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QSlider, QPushButton, QLineEdit, QGroupBox, QComboBox, QSplitter)
from PyQt5.QtCore import Qt, QTimer
import pyvista as pv
from pyvistaqt import QtInteractor
from scipy.integrate import solve_ivp
from helpers import MRP2C
from dynamics import dynamics, hit_ground

class RocketSimApp(QMainWindow):
    dark_theme_qss = """ ... """ # Stylesheet is unchanged

    def __init__(self):
        super().__init__()
        self.setWindowTitle("6-DOF Rocket Simulator & Design Studio")
        self.setGeometry(50, 50, 1800, 1000)

        # Core variables
        self.simulation_running = False
        self.p, self.m_dry = {}, 0.0
        self.apogee, self.apogee_pos = 0.0, np.zeros(3)
        
        # --- NEW: Animation and Simulation Time Control ---
        self.solution = None # Will hold the dense output solution object
        self.current_sim_time = 0.0
        self.animation_timer = QTimer(self)
        self.animation_timer.timeout.connect(self.update_animation)
        self.ANIMATION_INTERVAL_MS = 16 # for ~60 FPS

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QHBoxLayout(self.central_widget)
        
        self.control_panel = self.create_control_panel()
        self.plotter_widget = self.create_plotter_widget()

        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.addWidget(self.control_panel)
        self.splitter.addWidget(self.plotter_widget)
        self.splitter.setSizes([int(self.width() * 0.25), int(self.width() * 0.75)])
        self.main_layout.addWidget(self.splitter)
        
        self.reset_simulation()

    def create_control_panel(self):
        # ... (This function remains unchanged) ...
        control_panel = QWidget()
        main_control_layout = QVBoxLayout(control_panel)
        main_control_layout.setSpacing(15)

        builder_group = QGroupBox("Rocket Design Studio")
        builder_layout = QVBoxLayout(builder_group)
        self.dia_slider = self.create_slider("Body Diameter (m)", 10, 100, 30, builder_layout, 0.01, True, self.update_rocket_model)
        self.len_slider = self.create_slider("Body Length (m)", 50, 400, 100, builder_layout, 0.01, True, self.update_rocket_model)
        self.nose_slider = self.create_slider("Nose Length (m)", 10, 200, 50, builder_layout, 0.01, True, self.update_rocket_model)
        self.fin_h_slider = self.create_slider("Fin Height (m)", 5, 100, 20, builder_layout, 0.01, True, self.update_rocket_model)
        self.fin_c_slider = self.create_slider("Fin Chord (m)", 5, 100, 15, builder_layout, 0.01, True, self.update_rocket_model)
        self.dry_mass_label = QLabel("Est. Dry Mass: --- kg")
        builder_layout.addWidget(self.dry_mass_label)
        main_control_layout.addWidget(builder_group)

        prop_engine_group = QGroupBox("Propulsion System")
        prop_engine_layout = QVBoxLayout(prop_engine_group)
        self.fuel_mass_slider = self.create_slider("Fuel Mass (kg)", 10, 500, 90, prop_engine_layout, 1.0, False, self.update_burn_time)
        self.thrust_slider = self.create_slider("Thrust (kN)", 1, 100, 40, prop_engine_layout, 0.1, True, self.update_burn_time)
        self.isp_slider = self.create_slider("Specific Impulse (s)", 100, 400, 205, prop_engine_layout, 1.0, False, self.update_burn_time)
        self.thrust_x_slider = self.create_slider("Thrust X-Align (N)", -200, 200, 0, prop_engine_layout)
        self.thrust_y_slider = self.create_slider("Thrust Y-Align (N)", -200, 200, 0, prop_engine_layout)
        self.burn_time_label = QLabel("Est. Burn Time: --- s")
        prop_engine_layout.addWidget(self.burn_time_label)
        self.fuel_label = QLabel("Fuel: 100.00 %")
        prop_engine_layout.addWidget(self.fuel_label)
        main_control_layout.addWidget(prop_engine_group)

        sim_launch_group = QGroupBox("Simulation & Launch Control")
        sim_launch_layout = QVBoxLayout(sim_launch_group)
        self.pitch_slider = self.create_slider("Launch Pitch (°)", -15, 15, 0, sim_launch_layout)
        self.speed_slider = self.create_slider("Simulation Speed", 1, 40, 10, sim_launch_layout, 0.1, True)
        sim_launch_layout.addWidget(QLabel("Camera Mode:"))
        self.camera_mode_box = QComboBox()
        self.camera_mode_box.addItems(["Chase Cam", "Fit Trajectory", "Free Look"])
        self.camera_mode_box.currentIndexChanged.connect(self.on_camera_mode_change)
        sim_launch_layout.addWidget(self.camera_mode_box)
        sim_launch_layout.addWidget(QLabel("Max Simulation Time (s):"))
        self.time_input = QLineEdit("600")
        sim_launch_layout.addWidget(self.time_input)
        self.run_button, self.reset_button = QPushButton("Run Simulation"), QPushButton("Reset")
        self.run_button.clicked.connect(self.run_simulation)
        self.reset_button.clicked.connect(self.reset_simulation)
        sim_launch_layout.addWidget(self.run_button)
        sim_launch_layout.addWidget(self.reset_button)
        self.apogee_label = QLabel("Apogee: --- m")
        sim_launch_layout.addWidget(self.apogee_label)
        
        main_control_layout.addStretch()
        main_control_layout.addWidget(sim_launch_group)
        return control_panel


    def create_slider(self, name, min_val, max_val, initial_val, layout, factor=1.0, is_float=False, on_change_func=None):
        # ... (This function remains unchanged) ...
        label_text = f"{name}: {initial_val * factor:.2f}" if is_float else f"{name}: {int(initial_val * factor)}"
        label = QLabel(label_text)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(min_val, max_val)
        slider.setValue(initial_val)

        def update_label_and_call_func(value):
            label.setText(f"{name}: {value * factor:.2f}" if is_float else f"{name}: {int(value * factor)}")
            if on_change_func:
                on_change_func()
        
        slider.valueChanged.connect(update_label_and_call_func)
        layout.addWidget(label)
        layout.addWidget(slider)
        return slider


    def update_rocket_model(self, _=None):
        # ... (This function remains unchanged) ...
        body_tube_dia, body_tube_len, nose_cone_len, fin_height, fin_chord = (
            self.dia_slider.value() * 0.01, self.len_slider.value() * 0.01,
            self.nose_slider.value() * 0.01, self.fin_h_slider.value() * 0.01,
            self.fin_c_slider.value() * 0.01)

        body_density, nose_density, fin_density = 5.0, 2700, 10.0
        body_r = body_tube_dia / 2
        body_mass = body_tube_len * (2 * np.pi * body_r) * body_density
        nose_mass = (1/3) * np.pi * body_r**2 * nose_cone_len * nose_density
        fin_mass = 4 * (fin_height * fin_chord) * fin_density
        self.m_dry = body_mass + nose_mass + fin_mass
        self.dry_mass_label.setText(f"Est. Dry Mass: {self.m_dry:.2f} kg")

        body = pv.Cylinder(center=(0, 0, body_tube_len/2), direction=(0, 0, 1), radius=body_r, height=body_tube_len)
        nose = pv.Cone(center=(0, 0, body_tube_len), direction=(0, 0, 1), radius=body_r, height=nose_cone_len)
        fin1 = pv.Box(bounds=(-0.01, 0.01, body_r, body_r + fin_height, 0, fin_chord))
        fin2, fin3, fin4 = fin1.copy().rotate_z(90), fin1.copy().rotate_z(180), fin1.copy().rotate_z(270)
        
        full_rocket_mesh = body + nose + fin1 + fin2 + fin3 + fin4
        self.rocket_actor.mapper.dataset = full_rocket_mesh
        self.rocket_actor.user_matrix = np.eye(4)
        
        if hasattr(self, 'plotter') and self.plotter.renderer: self.plotter.render()
        self.update_burn_time()

    def update_burn_time(self, _=None):
        # ... (This function remains unchanged) ...
        fuel_mass = self.fuel_mass_slider.value()
        thrust_mag = self.thrust_slider.value() * 0.1 * 1000
        isp = self.isp_slider.value()
        g0 = 9.80665
        mdot = thrust_mag / (isp * g0) if thrust_mag > 0 and isp > 0 else 0
        self.burn_time_label.setText(f"Est. Burn Time: {fuel_mass / mdot:.1f} s" if mdot > 0 else "Est. Burn Time: --- s")


    def create_plotter_widget(self):
        # ... (This function remains unchanged) ...
        plotter_widget = QWidget()
        plotter_layout = QVBoxLayout(plotter_widget)
        plotter_layout.setContentsMargins(0, 0, 0, 0)
        self.plotter = QtInteractor(plotter_widget, auto_update=False)
        plotter_layout.addWidget(self.plotter.interactor)

        self.rocket_actor = self.plotter.add_mesh(pv.MultiBlock(), name="rocket", pbr=True, metallic=0.8, roughness=0.3)
        self.plume_actor = self.plotter.add_mesh(pv.Cone(), name="plume", color='orange', opacity=0.8, emissive=True)
        initial_line = pv.lines_from_points(np.zeros((2, 3)))
        self.trajectory_actor = self.plotter.add_mesh(initial_line, name="trajectory", color='cyan', line_width=5)

        ground = pv.Plane(center=(0,0,-0.1), direction=(0,0,1), i_size=20000, j_size=20000)
        try:
            self.plotter.add_mesh(ground, texture=pv.read_texture('https://www.textures.com/system/gallery/photos/Ground/Grass/36758/GroundGrass0032_1_S.jpg'))
        except:
            self.plotter.add_mesh(ground, color="#4A782E")

        self.plotter.set_background("#87CEEB")
        self.plotter.add_light(pv.Light(position=(1000, 2000, 5000), light_type='scene light'))
        return plotter_widget

    def run_simulation(self):
        if self.simulation_running: return
        self.reset_simulation(clear_trajectory=False)

        body_tube_dia, body_tube_len, nose_cone_len = (
            self.dia_slider.value()*0.01, self.len_slider.value()*0.01, self.nose_slider.value()*0.01)
        body_r = body_tube_dia / 2
        
        cg_nose = body_tube_len + (3/4)*nose_cone_len
        cg_body = body_tube_len / 2
        cg_fins = (self.fin_c_slider.value()*0.01) / 2
        cg_dry_z = (cg_nose * 1 + cg_body * 5 + cg_fins * 0.5) / (1+5+0.5)
        
        cp_nose = body_tube_len + (2/3)*nose_cone_len
        cp_fins = (self.fin_c_slider.value()*0.01) / 2
        cp_z = (cp_nose * 1 + cp_fins * 4) / (1+4)
        
        I_body_roll = 0.5 * self.m_dry * body_r**2
        I_body_pitch = (1/12) * self.m_dry * (3*body_r**2 + body_tube_len**2)
        
        fuel_mass = self.fuel_mass_slider.value()
        m_wet = self.m_dry + fuel_mass
        g0, thrust_mag, isp = 9.80665, self.thrust_slider.value() * 0.1 * 1000, self.isp_slider.value()

        self.p = {
            'm_wet': m_wet, 'm_dry': self.m_dry, 'g0': g0,
            'mdot': thrust_mag / (isp * g0) if isp > 0 and thrust_mag > 0 else 0,
            'T_B': np.array([self.thrust_x_slider.value(), self.thrust_y_slider.value(), thrust_mag]),
            'r_E_COM': np.array([0, 0, 0]), 'Aref': np.pi * body_r**2,
            'L': np.zeros(3), 'veh_h': body_tube_len, 'veh_r': body_r,
            'I_dry_roll': I_body_roll, 'I_dry_pitch_yaw': I_body_pitch,
            'cg_dry_z': cg_dry_z, 'cp_z': cp_z, 'cg_prop_z': body_tube_len/4,
        }

        pitch_rad = np.deg2rad(self.pitch_slider.value())
        sigma_0 = np.array([0, 1, 0]) * np.tan(pitch_rad / 4.0)
        initial_state = np.zeros(13)
        initial_state[0], initial_state[7:10] = m_wet, sigma_0

        print("Solving ODE...")
        self.run_button.setEnabled(False)
        QApplication.processEvents()

        max_sim_time = int(self.time_input.text())
        # --- KEY CHANGE: Use dense_output, remove t_eval ---
        self.solution = self.solve_dynamics(self.p, initial_state, max_sim_time)

        if len(self.solution.t_events[0]) > 0:
            print(f"Simulation stopped: Ground impact at {self.solution.t_events[0][0]:.2f} s.")
        else:
            print(f"Simulation stopped: Max time of {max_sim_time} s reached.")

        self.run_button.setEnabled(True)
        self.current_sim_time, self.apogee = 0.0, 0.0
        self.simulation_running = True
        self.on_camera_mode_change()
        self.animation_timer.start(self.ANIMATION_INTERVAL_MS)

    def solve_dynamics(self, p, initial_state, max_sim_time):
        t_span = [0, max_sim_time]
        return solve_ivp(fun=dynamics, t_span=t_span, y0=initial_state, method='RK45',
                         args=(p,), events=hit_ground, dense_output=True)

    def update_animation(self):
        if not self.simulation_running or not self.solution:
            self.animation_timer.stop()
            return

        # --- KEY CHANGE: Advance time based on sim speed and get interpolated state ---
        sim_speed = self.speed_slider.value() * 0.1
        time_increment = (self.ANIMATION_INTERVAL_MS / 1000.0) * sim_speed
        self.current_sim_time += time_increment

        # Check if simulation time has ended
        if self.current_sim_time > self.solution.t[-1]:
            self.animation_timer.stop()
            self.simulation_running = False
            self.plume_actor.SetVisibility(False)
            if self.apogee > 0:
                self.plotter.add_mesh(pv.Sphere(radius=20, center=self.apogee_pos), color='magenta', name="apogee_marker")
            self.on_camera_mode_change()
            return
        
        state = self.solution.sol(self.current_sim_time)
        pos, sigma = state[1:4], state[7:10]

        if pos[2] > self.apogee:
            self.apogee, self.apogee_pos = pos[2], pos
            self.apogee_label.setText(f"Apogee: {self.apogee:.1f} m")

        fuel_pct = max(0, ((state[0] - self.p['m_dry']) / (self.p['m_wet'] - self.p['m_dry'])) * 100) if (self.p['m_wet'] - self.p['m_dry']) > 0 else 0
        self.fuel_label.setText(f"Fuel: {fuel_pct:.2f}%")

        C_BN = MRP2C(sigma)
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = C_BN.T, pos
        self.rocket_actor.user_matrix = transform
        
        plume_height = 2.5 * (self.dia_slider.value() * 0.01)
        self.plume_actor.mapper.dataset = pv.Cone(center=(0,0,-plume_height/2), direction=(0,0,-1), height=plume_height, radius=plume_height*0.3)
        self.plume_actor.SetVisibility(bool(state[0] > self.p['m_dry']))
        self.plume_actor.user_matrix = transform

        # --- KEY CHANGE: Generate trajectory points from the solution function ---
        trajectory_times = np.linspace(0, self.current_sim_time, num=200)
        trajectory_points = self.solution.sol(trajectory_times)[1:4, :].T
        if trajectory_points.shape[0] > 1:
            self.trajectory_actor.mapper.dataset = pv.lines_from_points(trajectory_points)

        self.update_camera(pos, C_BN)
        self.plotter.render()

    def update_camera(self, pos, C_BN):
        # ... (This function remains unchanged) ...
        if self.camera_mode_box.currentText() == "Chase Cam":
            cam_pos = pos - (C_BN.T @ np.array([100, 0, -30])) + np.array([0, 0, 20])
            self.plotter.camera.position, self.plotter.camera.focal_point = cam_pos, pos
            self.plotter.camera.viewup = (0, 0, 1)

    def on_camera_mode_change(self, _=None):
        mode = self.camera_mode_box.currentText()
        self.plotter.renderer.enable_interactive = (mode == "Free Look")
        if mode == "Fit Trajectory" and self.solution:
            all_points = self.solution.sol(self.solution.t)[1:4, :].T
            if all_points.shape[0] > 1:
                self.plotter.reset_camera(bounds=pv.PolyData(all_points).bounds, render=False)
                self.plotter.camera.zoom(1.2)

    def reset_simulation(self, clear_trajectory=True):
        if self.simulation_running:
            self.animation_timer.stop()
        self.simulation_running, self.current_sim_time, self.apogee = False, 0.0, 0
        
        self.apogee_label.setText("Apogee: --- m")
        self.fuel_label.setText("Fuel: 100.00 %")

        self.update_rocket_model()
        self.plume_actor.SetVisibility(False)
        
        if clear_trajectory:
            self.trajectory_actor.mapper.dataset = pv.PolyData()

        if "apogee_marker" in self.plotter.actors:
            self.plotter.remove_actor("apogee_marker", render=False)

        body_len = self.len_slider.value() * 0.01
        self.plotter.camera.position = [10, -10, body_len/2 + 1]
        self.plotter.camera.focal_point = (0, 0, body_len/2)
        self.plotter.camera.viewup = (0, 0, 1)
        self.plotter.camera.zoom(1.5)
        
        self.on_camera_mode_change()
        self.plotter.render()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyleSheet(RocketSimApp.dark_theme_qss)
    window = RocketSimApp()
    window.show()
    sys.exit(app.exec_())