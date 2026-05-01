import sys
import numpy as np
import matplotlib
matplotlib.use("Qt5Agg")
from PyQt5.QtWidgets import (QApplication, QWidget, QLabel, QLineEdit, QPushButton, 
                            QGridLayout, QVBoxLayout, QHBoxLayout, QGroupBox,
                            QSlider, QSpinBox, QMessageBox, QTabWidget, QComboBox,
                            QCheckBox)

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.integrate import solve_ivp
from scipy.constants import e, epsilon_0, m_p, pi
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib import cm
import pygame
import threading

# 设置中文字体和数学公式字体兼容
rcParams['font.family'] = ['SimHei']              # 适配中文
rcParams['axes.unicode_minus'] = False            # 正确显示负号
rcParams['mathtext.fontset'] = 'stix'             # 使用 STIX 数学字体显示公式

# 物理常数
e_charge = 1.602e-19  # 元电荷 (C)
k_coulomb = 8.988e9  # 库仑常数 (N·m²/C²)
Z_alpha = 2  # α粒子电荷数
m_alpha = 6.644e-27  # α粒子质量 (kg)
m_gold = 3.27e-25  # 金原子核质量 (kg)

class RutherfordScatteringApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("卢瑟福散射模拟")
        self.setGeometry(100, 100, 1400, 800)
        
        # 创建主布局和标签页
        self.tabs = QTabWidget()
        
        # 添加四个功能标签页
        self.tab_basic = QWidget()
        self.tab_pygame = QWidget()
        self.tab_verification = QWidget()
        self.tab_enhanced = QWidget()
        
        self.tabs.addTab(self.tab_basic, "金原子不可动")
        self.tabs.addTab(self.tab_pygame, "PyGame模拟(适用大量粒子)")
        self.tabs.addTab(self.tab_verification, "只验证散射定律，不绘图")
        self.tabs.addTab(self.tab_enhanced, "金原子可动")
        
        # 初始化各标签页
        self.init_basic_tab()
        self.init_pygame_tab()
        self.init_verification_tab()
        self.init_enhanced_tab()
        
        # 主布局
        main_layout = QVBoxLayout(self)
        main_layout.addWidget(self.tabs)
        
        # 共享变量
        self.angles = None
        self.trajectories = []
        self.simulation_history = []
    
    # ------------------------- 基本模拟标签页 -------------------------
    def init_basic_tab(self):
        layout = QHBoxLayout(self.tab_basic)
        left = QVBoxLayout()
        
        # 参数输入
        form = QVBoxLayout()
        form.addWidget(QLabel("初速度 v0 (m/s):"))
        self.v0_input_basic = QLineEdit("2e7")
        self.v0_input_basic.setFixedHeight(40)
        form.addWidget(self.v0_input_basic)
        
        form.addWidget(QLabel("瞄准距离 b (m):"))
        self.b_input_basic = QLineEdit("2e-14")
        self.b_input_basic.setFixedHeight(40)
        form.addWidget(self.b_input_basic)
        
        form.addWidget(QLabel("粒子数量:"))
        self.num_particles_basic = QSpinBox()
        self.num_particles_basic.setRange(1, 10)
        self.num_particles_basic.setValue(1)
        form.addWidget(self.num_particles_basic)
        
        self.slider_basic = QSlider(Qt.Horizontal)
        self.slider_basic.setRange(1, 10)
        self.slider_basic.setValue(1)
        self.slider_basic.valueChanged.connect(self.num_particles_basic.setValue)
        self.num_particles_basic.valueChanged.connect(self.slider_basic.setValue)
        form.addWidget(self.slider_basic)
        
        left.addLayout(form)
        
        # 数字键盘
        grid = QGridLayout()
        keys = [['7', '8', '9', 'e'],
                ['4', '5', '6', '.'], 
                ['1', '2', '3', '-'],
                ['0', '清除', '退格', '切换']]
        for r, row in enumerate(keys):
            for c, key in enumerate(row):
                btn = QPushButton(key)
                btn.setFixedSize(60, 40)
                btn.clicked.connect(lambda _, k=key: self.key_clicked_basic(k))
                grid.addWidget(btn, r, c)
        left.addLayout(grid)
        
        # 模拟按钮
        sim_btn = QPushButton("开始模拟")
        sim_btn.setFixedHeight(40)
        sim_btn.clicked.connect(self.run_basic_simulation)
        left.addWidget(sim_btn)
        
        layout.addLayout(left)
        
        # 绘图区域
        self.figure_basic = plt.figure(figsize=(8, 8))
        self.canvas_basic = FigureCanvas(self.figure_basic)
        self.ax_basic = self.figure_basic.add_subplot(111)
        layout.addWidget(self.canvas_basic, stretch=1)
        
        self.active_input_basic = self.v0_input_basic
    
    def key_clicked_basic(self, key):
        current = self.active_input_basic.text()
        if key == '退格':
            self.active_input_basic.setText(current[:-1])
        elif key == '清除':
            self.active_input_basic.clear()
        elif key == '切换':
            self.active_input_basic = (self.b_input_basic if self.active_input_basic == self.v0_input_basic 
                                      else self.v0_input_basic)
        else:
            self.active_input_basic.setText(current + key)
    
    def compute_basic_trajectory(self, v0, x0, y0, t_max=2e-20, N=1000):
        r0 = np.array([x0, y0])
        v0_vec = np.array([v0, 0])
        dt = t_max / N
        pos = [r0]
        vel = [v0_vec]
        
        for _ in range(N):
            r = pos[-1]
            v = vel[-1]
            r_norm = np.linalg.norm(r)
            F = k_coulomb * Z_alpha * 79 * e_charge**2 * r / r_norm**3
            a = F / m_alpha
            v_next = v + a * dt
            r_next = r + v_next * dt
            
            if np.linalg.norm(r_next) > 5e-13:
                break
                
            vel.append(v_next)
            pos.append(r_next)
            
        return np.array(pos)
    
    def run_basic_simulation(self):
        try:
            v0 = float(self.v0_input_basic.text())
            b = float(self.b_input_basic.text())
            n = self.num_particles_basic.value()
        except ValueError:
            return
        
        self.ax_basic.clear()
        self.ax_basic.set_title("α粒子散射轨迹")
        self.ax_basic.set_xlabel("x (米)")
        self.ax_basic.set_ylabel("y (米)")
        self.ax_basic.set_xlim(-3e-13, 3e-13)
        self.ax_basic.set_ylim(-3e-13, 3e-13)
        self.ax_basic.set_aspect('equal')
        self.ax_basic.grid()
        self.ax_basic.plot([0], [0], 'yo', markersize=12, label='金原子核')
        
        x0 = -2e-13
        y_positions = np.linspace(-b, b, n)
        self.trajectories = [self.compute_basic_trajectory(v0, x0, y) for y in y_positions]
        
        self.lines = []
        self.dots = []
        draw_line = n <= 50
        
        for traj in self.trajectories:
            if draw_line:
                line, = self.ax_basic.plot([], [], '-', linewidth=1)
            else:
                line, = self.ax_basic.plot([], [], '', linewidth=0)
            dot, = self.ax_basic.plot([], [], 'o', markersize=4)
            self.lines.append(line)
            self.dots.append(dot)
        
        self.max_len = max(len(traj) for traj in self.trajectories)
        
        def update(frame):
            for i, traj in enumerate(self.trajectories):
                if frame < len(traj):
                    x = traj[:frame+1, 0]
                    y = traj[:frame+1, 1]
                    self.lines[i].set_data(x, y)
                    self.dots[i].set_data([x[-1]], [y[-1]])
            return self.lines + self.dots
        
        self.anim_basic = FuncAnimation(self.figure_basic, update,
                                      frames=self.max_len,
                                      interval=0.01, blit=True, repeat=False)
        self.canvas_basic.draw()
    
    # ------------------------- PyGame动画标签页 -------------------------
    def init_pygame_tab(self):
        layout = QVBoxLayout(self.tab_pygame)
        
        # 参数输入
        form = QVBoxLayout()
        form.addWidget(QLabel("初速度 v0 (m/s):"))
        self.v0_input_pygame = QLineEdit("2e7")
        form.addWidget(self.v0_input_pygame)
        
        form.addWidget(QLabel("瞄准距离 b (m):"))
        self.b_input_pygame = QLineEdit("2e-13")
        form.addWidget(self.b_input_pygame)
        
        form.addWidget(QLabel("粒子数量:"))
        self.num_particles_pygame = QSpinBox()
        self.num_particles_pygame.setRange(1, 100000)
        self.num_particles_pygame.setValue(100)
        form.addWidget(self.num_particles_pygame)
        
        self.slider_pygame = QSlider(Qt.Horizontal)
        self.slider_pygame.setRange(1, 100000)
        self.slider_pygame.setValue(100)
        self.slider_pygame.valueChanged.connect(self.num_particles_pygame.setValue)
        self.num_particles_pygame.valueChanged.connect(self.slider_pygame.setValue)
        form.addWidget(self.slider_pygame)
        
        form.addWidget(QLabel("动画帧率(最大240):"))
        self.fps_slider = QSlider(Qt.Horizontal)
        self.fps_slider.setRange(1, 240)
        self.fps_slider.setValue(240)
        form.addWidget(self.fps_slider)
        
        layout.addLayout(form)
        
        # 按钮
        btn_layout = QHBoxLayout()
        self.start_btn = QPushButton("开始模拟")
        self.start_btn.clicked.connect(self.start_pygame_simulation)
        btn_layout.addWidget(self.start_btn)
        
        self.verify_btn = QPushButton("验证散射定律(粒子数必须大于1000)")
        self.verify_btn.clicked.connect(self.verify_rutherford)
        btn_layout.addWidget(self.verify_btn)
        
        layout.addLayout(btn_layout)
        
        # 状态标签
        self.status_label_pygame = QLabel("就绪")
        layout.addWidget(self.status_label_pygame)
    
    def compute_pygame_trajectories(self, v0, b, N):
        t_end = 2 * b / v0
        t_eval = np.linspace(0, t_end, 600)
        b_list = np.linspace(-b, b, N)
        trajectories = []
        angles = []
        
        for bi in b_list:
            r0 = np.array([-0.5 * b, bi])
            v0_vec = np.array([v0, 0])
            y0 = np.concatenate((r0, v0_vec))
            
            def deriv(t, y):
                r, v = y[:2], y[2:]
                r_norm = np.linalg.norm(r)
                F = k_coulomb * Z_alpha * 79 * e_charge**2 * r / r_norm**3
                a = F / m_alpha
                return np.concatenate((v, a))
            
            sol = solve_ivp(deriv, [0, t_end], y0, t_eval=t_eval, rtol=1e-6)
            traj = np.stack((sol.y[0], sol.y[1]), axis=1)
            trajectories.append(traj)
            
            vin = np.array([v0, 0])
            vout = sol.y[2:4, -1]
            cos_theta = np.dot(vin, vout) / (np.linalg.norm(vin) * np.linalg.norm(vout))
            theta = np.arccos(np.clip(cos_theta, -1, 1))
            angles.append(theta)
            
        return trajectories, np.array(angles)
    
    def run_pygame_animation(self, trajectories, b, fps):
        pygame.init()
        W, H = 900, 900
        screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption("卢瑟福散射模拟")
        clock = pygame.time.Clock()
        center = np.array([W // 2, H // 2])
        scale = 2 * b if b > 1.5e-13 else 3e-13
        
        def to_screen(pos):
            return ((pos / scale) * (W // 2) + center).astype(int)
        
        screen_trajs = [[to_screen(p) for p in traj] for traj in trajectories]
        max_len = max(len(t) for t in screen_trajs)
        colors = (plt.cm.tab20(np.linspace(0, 1, 20))[:, :3] * 255).astype(int)
        many = len(screen_trajs) > 1000
        font = pygame.font.SysFont("Arial", 14)
        
        frame = 0
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
            
            screen.fill((255, 255, 255))
            
            # 坐标轴
            pygame.draw.line(screen, (0, 0, 0), (0, center[1]), (W, center[1]), 2)
            pygame.draw.line(screen, (0, 0, 0), (center[0], 0), (center[0], H), 2)
            
            # 坐标刻度
            ticks = np.linspace(-scale, scale, 5)
            for tick in ticks:
                x = to_screen(np.array([tick, 0]))[0]
                y = to_screen(np.array([0, tick]))[1]
                txtx = font.render(f"{tick:.1e}", True, (0, 0, 0))
                txty = font.render(f"{-tick:.1e}", True, (0, 0, 0))
                screen.blit(txtx, (x + 3, center[1] + 6))
                screen.blit(txty, (center[0] + 5, y - 12))
            
            # 原子核
            pygame.draw.circle(screen, (255, 255, 0), center, 6)
            
            # 粒子轨迹/位置
            for i, traj in enumerate(screen_trajs):
                if frame < len(traj):
                    color = tuple(colors[i % 20])
                    if not many and frame > 1:
                        pygame.draw.lines(screen, color, False, traj[:frame], 1)
                    x, y = traj[frame]
                    pygame.draw.circle(screen, color, (x, y), 2)
            
            pygame.display.flip()
            if frame < max_len - 1:
                frame += 1
            clock.tick(fps)
        
        pygame.quit()
    
    def start_pygame_simulation(self):
        try:
            v0 = float(self.v0_input_pygame.text())
            b = float(self.b_input_pygame.text())
            N = self.num_particles_pygame.value()
            fps = self.fps_slider.value()
        except ValueError:
            QMessageBox.warning(self, "输入错误", "请输入有效的 v0 和 b")
            return
        
        def run():
            self.status_label_pygame.setText("计算中...")
            QApplication.processEvents()
            
            trajectories, angles = self.compute_pygame_trajectories(v0, b, N)
            self.angles = angles
            self.status_label_pygame.setText("正在运行PyGame动画...")
            self.run_pygame_animation(trajectories, b, fps)
            self.status_label_pygame.setText("PyGame动画完成")
        
        threading.Thread(target=run).start()
    
    def verify_rutherford(self):
        if self.angles is None:
            QMessageBox.information(self, "未模拟", "请先运行模拟")
        else:
            self.verify_scattering_law(self.angles)
    
    def verify_scattering_law(self, angles):
        if len(angles) < 1000:
            QMessageBox.warning(None, "样本不足", "粒子数量少于1000，无法验证散射定律")
            return
        
        theta_deg = np.degrees(angles)
        theta_deg = theta_deg[theta_deg > 0]
        
        bins = np.linspace(0, 180, 90)
        hist, _ = np.histogram(theta_deg, bins=bins)
        center = (bins[:-1] + bins[1:]) / 2
        
        theo = 1 / (np.sin(np.radians(center / 2))**4 + 1e-6)
        theo = theo / theo.max() * hist.max()

        plt.close('all') #清除历史图像
        plt.figure(figsize=(8, 5))
        plt.bar(center, hist, width=2, alpha=0.6, label="模拟散射")
        plt.plot(center, theo, 'r-', lw=2, label="理论曲线")
        plt.xlabel("散射角 (°)")
        plt.ylabel("粒子数")
        plt.title("卢瑟福散射验证")
        plt.legend()
        plt.grid(True)
        plt.show()
    
    # ------------------------- 只验证，不绘图 -------------------------
    def init_verification_tab(self):
        layout = QVBoxLayout(self.tab_verification)
        
        # 参数输入
        grid = QGridLayout()
        
        grid.addWidget(QLabel("原子序数："), 0, 0)
        self.edit_atomicNumber = QLineEdit("79")
        grid.addWidget(self.edit_atomicNumber, 0, 1)
        
        grid.addWidget(QLabel("金原子密度 (个/m³)："), 1, 0)
        self.edit_density = QLineEdit("5.9e28")
        grid.addWidget(self.edit_density, 1, 1)
        
        grid.addWidget(QLabel("入射流强度 (个/m²·s)："), 2, 0)
        self.edit_flux = QLineEdit("3e7")
        grid.addWidget(self.edit_flux, 2, 1)
        
        grid.addWidget(QLabel("靶厚度 (m)："), 3, 0)
        self.edit_thickness = QLineEdit("1e-6")
        grid.addWidget(self.edit_thickness, 3, 1)
        
        grid.addWidget(QLabel("散射粒子数量："), 4, 0)
        self.edit_Nparticles = QLineEdit("100000000")
        grid.addWidget(self.edit_Nparticles, 4, 1)
        
        grid.addWidget(QLabel("b 的最大值 (m)："), 5, 0)
        self.edit_bmax = QLineEdit("1e-10")
        grid.addWidget(self.edit_bmax, 5, 1)
        
        groupBox = QGroupBox("参数设置")
        groupBox.setLayout(grid)
        
        # 开始按钮
        self.button_start_verify = QPushButton("开始验证")
        self.button_start_verify.clicked.connect(self.run_verification)
        
        layout.addWidget(groupBox)
        layout.addWidget(self.button_start_verify)
    
    def run_verification(self):
        try:
            Z_target = float(self.edit_atomicNumber.text())
            density = float(self.edit_density.text())
            flux = float(self.edit_flux.text())
            thickness = float(self.edit_thickness.text())
            N_particles = int(self.edit_Nparticles.text())
            b_max = float(self.edit_bmax.text())
        except ValueError:
            QMessageBox.warning(self, "输入错误", "请检查输入参数格式是否正确！")
            return
        
        self.do_rutherford_verification(Z_target, density, flux, thickness, N_particles, b_max)
    
    def do_rutherford_verification(self, Z_target, density, flux, thickness, N_particles, b_max):
        # 模拟散射粒子
        b = np.random.uniform(-b_max, b_max, N_particles)
        k = Z_alpha * Z_target * e_charge**2 / (4 * pi * epsilon_0)
        theta = 2 * np.arctan(k / (2 * 5.5e6 * e_charge * np.abs(b)))
        theta_deg = np.degrees(theta)
        theta_deg = theta_deg[(theta_deg > 1) & (theta_deg < 179)]
        
        angle_edges = np.arange(20, 151, 1)
        angle_centers = angle_edges[:-1] + 0.5
        
        def solid_angle(theta1_deg, theta2_deg):
            theta1 = np.radians(theta1_deg)
            theta2 = np.radians(theta2_deg)
            return 2 * pi * (np.cos(theta1) - np.cos(theta2))
        
        dn_domega_exp = []
        for i in range(len(angle_edges) - 1):
            t1, t2 = angle_edges[i], angle_edges[i+1]
            count = np.sum((theta_deg >= t1) & (theta_deg < t2))
            omega = solid_angle(t1, t2)
            dn_domega_exp.append(count / omega)
        
        # 理论公式
        m_alpha = 4 * m_p
        v = np.sqrt(2 * 5.5e6 * e_charge / m_alpha)
        theta_smooth_deg = np.linspace(20, 150, 1000)
        theta_smooth_rad = np.radians(theta_smooth_deg)
        A = (1 / (4 * pi * epsilon_0))**2 * density * flux * thickness * (Z_target * e_charge**2 / (m_alpha * v**2))**2
        dn_domega_theory = (A / (np.sin(theta_smooth_rad / 2)**4))
        
        # 绘图

        plt.close('all')
        plt.figure(figsize=(12, 6))
        plt.bar(angle_centers, dn_domega_exp, width=1, alpha=0.6, label='模拟值 dn/dΩ')
        plt.plot(theta_smooth_deg, dn_domega_theory, 'r-', label='理论值')
        plt.xlabel('散射角 θ (度)')
        plt.ylabel('dn/dΩ (单位: 个/sr)')
        plt.title('卢瑟福散射：模拟结果与理论计算结果对比')
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()
    
    # ------------------------- 金原子可动 -------------------------
    def init_enhanced_tab(self):
        
        # 主布局
        main_layout = QHBoxLayout(self.tab_enhanced)
        
        # 左侧控制面板
        control_panel = QVBoxLayout()
        control_panel.setSpacing(15)
        
        # 参数输入组
        param_group = QGroupBox("模拟参数")
        param_layout = QGridLayout()
        
        # 初速度输入
        param_layout.addWidget(QLabel("初速度 v0 (m/s):"), 0, 0)
        self.v0_input_enhanced = QLineEdit("2e7")
        self.v0_input_enhanced.setFixedHeight(40)
        param_layout.addWidget(self.v0_input_enhanced, 0, 1)
        
        # 碰撞参数输入
        param_layout.addWidget(QLabel("碰撞参数 b (m):"), 1, 0)
        self.b_input_enhanced = QLineEdit("1e-14")
        self.b_input_enhanced.setFixedHeight(40)
        param_layout.addWidget(self.b_input_enhanced, 1, 1)
        
        # 金原子核质量选项
        param_layout.addWidget(QLabel("金原子核质量:"), 2, 0)
        self.mass_combo = QComboBox()
        self.mass_combo.addItems(["实际质量 (固定)", "简化模型 (可移动)"])
        self.mass_combo.setCurrentIndex(1)
        self.mass_combo.setFixedHeight(40)
        param_layout.addWidget(self.mass_combo, 2, 1)
        
        # 粒子数量控制
        param_layout.addWidget(QLabel("粒子数量:"), 3, 0)
        self.num_particles_enhanced = QSpinBox()
        self.num_particles_enhanced.setRange(1, 100)
        self.num_particles_enhanced.setValue(1)
        self.num_particles_enhanced.setFixedHeight(40)
        param_layout.addWidget(self.num_particles_enhanced, 3, 1)
        
        # 显示选项
        param_layout.addWidget(QLabel("显示选项:"), 4, 0)
        self.trace_checkbox = QCheckBox("显示金原子核轨迹")
        self.trace_checkbox.setChecked(True)
        param_layout.addWidget(self.trace_checkbox, 4, 1)
        
        param_group.setLayout(param_layout)
        control_panel.addWidget(param_group)
        
        # 数字键盘
        numpad_group = QGroupBox("数字键盘")
        numpad_layout = QGridLayout()
        
        keys = [['7', '8', '9', 'e'],
                ['4', '5', '6', '-'],
                ['1', '2', '3', '+'],
                ['0', '.', '退格', '清除']]
        
        for r, row in enumerate(keys):
            for c, key in enumerate(row):
                btn = QPushButton(key)
                btn.setFixedSize(70, 50)
                btn.clicked.connect(lambda _, k=key: self.key_clicked_enhanced(k))
                numpad_layout.addWidget(btn, r, c)
        
        numpad_group.setLayout(numpad_layout)
        control_panel.addWidget(numpad_group)
        
        # 模拟控制按钮
        self.sim_btn_enhanced = QPushButton("开始模拟")
        self.sim_btn_enhanced.setFixedHeight(50)
        self.sim_btn_enhanced.clicked.connect(self.run_enhanced_simulation)
        control_panel.addWidget(self.sim_btn_enhanced)
        
        # 重置按钮
        self.reset_btn_enhanced = QPushButton("退出软件")
        self.reset_btn_enhanced.setFixedHeight(50)
        self.reset_btn_enhanced.clicked.connect(self.reset_enhanced_simulation)
        control_panel.addWidget(self.reset_btn_enhanced)
        
        # 状态信息
        self.status_label_enhanced = QLabel("就绪")
        control_panel.addWidget(self.status_label_enhanced)
        
        # 金原子核位移信息
        self.displacement_label = QLabel("金原子核位移: 0 m")
        control_panel.addWidget(self.displacement_label)
        
        # 理论公式
        formula_label = QLabel("理论散射角: θ = 2·arctan(k·q1·q2/(m·(v_0^2)·b))")
        control_panel.addWidget(formula_label)
        
        # 添加控制面板到主布局
        main_layout.addLayout(control_panel, 1)
        
        # 右侧绘图区域
        self.figure_enhanced = plt.figure(figsize=(10, 8))
        self.canvas_enhanced = FigureCanvas(self.figure_enhanced)
        
        # 创建子图
        gs = self.figure_enhanced.add_gridspec(2, 2, width_ratios=[3, 1], height_ratios=[3, 1])
        self.ax_main_enhanced = self.figure_enhanced.add_subplot(gs[0, 0])  # 主轨迹图
        self.ax_displacement_enhanced = self.figure_enhanced.add_subplot(gs[1, 0])  # 位移图
        self.ax_info_enhanced = self.figure_enhanced.add_subplot(gs[:, 1])  # 信息图
        
        # 设置主图
        self.ax_main_enhanced.set_title("α粒子与金原子核散射轨迹", fontsize=16)
        self.ax_main_enhanced.set_xlabel("x (m)", fontsize=12)
        self.ax_main_enhanced.set_ylabel("y (m)", fontsize=12)
        self.ax_main_enhanced.grid(True, linestyle='--', alpha=0.7)
        self.ax_main_enhanced.set_aspect('equal')
        
        # 设置位移图
        self.ax_displacement_enhanced.set_title("金原子核位移随时间变化", fontsize=14)
        self.ax_displacement_enhanced.set_xlabel("时间 (×10^-21s)", fontsize=10)
        self.ax_displacement_enhanced.set_ylabel("位移 (m)", fontsize=10)
        self.ax_displacement_enhanced.grid(True, linestyle='--', alpha=0.7)
        
        # 设置信息图
        self.ax_info_enhanced.set_title("模拟信息", fontsize=14)
        self.ax_info_enhanced.axis('off')
        
        # 添加绘图区域到主布局
        main_layout.addWidget(self.canvas_enhanced, 3)
        
        # 初始化变量
        self.active_input_enhanced = self.v0_input_enhanced
        self.anim_enhanced = None
    
    def key_clicked_enhanced(self, key):
        current = self.active_input_enhanced.text()
        if key == '退格':
            self.active_input_enhanced.setText(current[:-1])
        elif key == '清除':
            self.active_input_enhanced.clear()
        elif key == 'e':
            self.active_input_enhanced.setText(current + 'e')
        elif key == '+':
            self.active_input_enhanced.setText(current + '+')
        elif key == '-':
            self.active_input_enhanced.setText(current + '-')
        else:
            self.active_input_enhanced.setText(current + key)
    
    def compute_enhanced_trajectory(self, v0, b, mass_option):
        """计算α粒子和金原子核的轨迹"""
        # 这部分代码与原始4.py中的compute_trajectory方法基本相同
        # 由于篇幅限制，这里只展示关键部分
        
        # 初始位置：金原子核在原点，α粒子在(-R, b)
        R = 3e-13  # 初始距离
        alpha_x0 = -R
        alpha_y0 = b
        gold_x0 = 0
        gold_y0 = 0
        
        # 初始速度：α粒子沿x轴正方向，金原子核静止
        alpha_vx0 = v0
        alpha_vy0 = 0
        gold_vx0 = 0
        gold_vy0 = 0
        
        # 时间步长和最大步数
        dt = 1e-21  # 时间步长 (s)
        max_steps = 3000
        
        # 存储轨迹
        alpha_x_vals = [alpha_x0]
        alpha_y_vals = [alpha_y0]
        gold_x_vals = [gold_x0]
        gold_y_vals = [gold_y0]
        
        # 存储位移
        displacements = [0]
        times = [0]
        
        # 数值积分 - RK4方法
        for step in range(1, max_steps):
            # 当前状态
            alpha_x = alpha_x_vals[-1]
            alpha_y = alpha_y_vals[-1]
            gold_x = gold_x_vals[-1]
            gold_y = gold_y_vals[-1]
            
            # 相对位置向量
            dx = alpha_x - gold_x
            dy = alpha_y - gold_y
            r = np.sqrt(dx ** 2 + dy ** 2)
            
            # 避免除以零
            if r < 1e-15:
                break
            
            # 库仑力大小 (F = k*q1*q2/r^2)
            F_mag = k_coulomb * Z_alpha * 79 * e_charge**2 / r ** 2
            
            # α粒子加速度
            alpha_ax = F_mag * dx / (r * m_alpha)
            alpha_ay = F_mag * dy / (r * m_alpha)
            
            # 金原子核加速度
            if mass_option == 0:  # 固定质量
                gold_ax = 0
                gold_ay = 0
            else:  # 可移动质量
                gold_ax = -F_mag * dx / (r * m_gold)
                gold_ay = -F_mag * dy / (r * m_gold)
            
            # RK4方法 - α粒子
            # k1
            k1_alpha_vx = alpha_ax
            k1_alpha_vy = alpha_ay
            k1_alpha_x = alpha_vx0
            k1_alpha_y = alpha_vy0
            
            # k2
            alpha_ax2=(k_coulomb * Z_alpha * 79 * e_charge**2 / (r+(dt/2)*k1_alpha_x) ** 2* dx) / (r * m_alpha)
            alpha_ay2=(k_coulomb * Z_alpha * 79 * e_charge**2 / (r+(dt/2)*k1_alpha_y) ** 2* dy) / (r * m_alpha)
            k2_alpha_vx = alpha_ax2
            k2_alpha_vy = alpha_ay2
            k2_alpha_x = alpha_vx0 + k1_alpha_vx * dt / 2
            k2_alpha_y = alpha_vy0 + k1_alpha_vy * dt / 2
            
            # k3
            alpha_ax3 = (k_coulomb * Z_alpha * 79 * e_charge ** 2 / (r + (dt / 2) * k2_alpha_x) ** 2 * dx) / (
                        r * m_alpha)
            alpha_ay3 = (k_coulomb * Z_alpha * 79 * e_charge ** 2 / (r + (dt / 2) * k2_alpha_y) ** 2 * dy) / (
                        r * m_alpha)
            k3_alpha_vx = alpha_ax3
            k3_alpha_vy = alpha_ay3
            k3_alpha_x = alpha_vx0 + k2_alpha_vx * dt / 2
            k3_alpha_y = alpha_vy0 + k2_alpha_vy * dt / 2
            
            # k4
            alpha_ax4 = (k_coulomb * Z_alpha * 79 * e_charge ** 2 / (r + dt * k3_alpha_x) ** 2 * dx) / (
                        r * m_alpha)
            alpha_ay4 = (k_coulomb * Z_alpha * 79 * e_charge ** 2 / (r + dt * k3_alpha_y) ** 2 * dy) / (
                        r * m_alpha)
            k4_alpha_vx = alpha_ax4
            k4_alpha_vy = alpha_ay4
            k4_alpha_x = alpha_vx0 + k3_alpha_vx * dt
            k4_alpha_y = alpha_vy0 + k3_alpha_vy * dt
            
            # 组合
            alpha_vx_next = alpha_vx0 + (k1_alpha_vx + 2 * k2_alpha_vx + 2 * k3_alpha_vx + k4_alpha_vx) * dt / 6
            alpha_vy_next = alpha_vy0 + (k1_alpha_vy + 2 * k2_alpha_vy + 2 * k3_alpha_vy + k4_alpha_vy) * dt / 6
            alpha_x_next = alpha_x + (k1_alpha_x + 2 * k2_alpha_x + 2 * k3_alpha_x + k4_alpha_x) * dt / 6
            alpha_y_next = alpha_y + (k1_alpha_y + 2 * k2_alpha_y + 2 * k3_alpha_y + k4_alpha_y) * dt / 6
            
            # RK4方法 - 金原子核
            if mass_option == 1:  # 可移动质量
                # k1
                k1_gold_vx = gold_ax
                k1_gold_vy = gold_ay
                k1_gold_x = gold_vx0
                k1_gold_y = gold_vy0
                
                # k2
                gold_ax2 = -(k_coulomb * Z_alpha * 79 * e_charge ** 2 / (r + (dt/2) * k1_gold_x) ** 2 * dx) / (
                        r * m_gold)
                gold_ay2 = -(k_coulomb * Z_alpha * 79 * e_charge ** 2 / (r + (dt/2) * k1_gold_y) ** 2 * dy) / (
                        r * m_gold)
                k2_gold_vx = gold_ax2
                k2_gold_vy = gold_ay2
                k2_gold_x = gold_vx0 + k1_gold_vx * dt / 2
                k2_gold_y = gold_vy0 + k1_gold_vy * dt / 2
                
                # k3
                gold_ax3 = -(k_coulomb * Z_alpha * 79 * e_charge ** 2 / (r + (dt / 2) * k2_gold_x) ** 2 * dx) / (
                        r * m_gold)
                gold_ay3 = -(k_coulomb * Z_alpha * 79 * e_charge ** 2 / (r + (dt / 2) * k2_gold_y) ** 2 * dy) / (
                        r * m_gold)
                k3_gold_vx = gold_ax3
                k3_gold_vy = gold_ay3
                k3_gold_x = gold_vx0 + k2_gold_vx * dt / 2
                k3_gold_y = gold_vy0 + k2_gold_vy * dt / 2
                
                # k4
                gold_ax4 = -(k_coulomb * Z_alpha * 79 * e_charge ** 2 / (r + dt * k3_gold_x) ** 2 * dx) / (
                        r * m_gold)
                gold_ay4 = -(k_coulomb * Z_alpha * 79 * e_charge ** 2 / (r + dt * k3_gold_y) ** 2 * dy) / (
                        r * m_gold)
                k4_gold_vx = gold_ax4
                k4_gold_vy = gold_ay4
                k4_gold_x = gold_vx0 + k3_gold_vx * dt
                k4_gold_y = gold_vy0 + k3_gold_vy * dt
                
                # 组合
                gold_vx_next = gold_vx0 + (k1_gold_vx + 2 * k2_gold_vx + 2 * k3_gold_vx + k4_gold_vx) * dt / 6
                gold_vy_next = gold_vy0 + (k1_gold_vy + 2 * k2_gold_vy + 2 * k3_gold_vy + k4_gold_vy) * dt / 6
                gold_x_next = gold_x + (k1_gold_x + 2 * k2_gold_x + 2 * k3_gold_x + k4_gold_x) * dt / 6
                gold_y_next = gold_y + (k1_gold_y + 2 * k2_gold_y + 2 * k3_gold_y + k4_gold_y) * dt / 6
            else:
                gold_x_next = gold_x
                gold_y_next = gold_y
                gold_vx_next = 0
                gold_vy_next = 0
            
            # 检查粒子是否飞出模拟区域
            if (abs(alpha_x_next) > 5e-13 or abs(alpha_y_next) > 5e-13 or
                    abs(gold_x_next) > 5e-13 or abs(gold_y_next) > 5e-13):
                break
            
            # 保存结果
            alpha_x_vals.append(alpha_x_next)
            alpha_y_vals.append(alpha_y_next)
            gold_x_vals.append(gold_x_next)
            gold_y_vals.append(gold_y_next)
            
            # 更新速度和位置用于下一步
            alpha_vx0 = alpha_vx_next
            alpha_vy0 = alpha_vy_next
            gold_vx0 = gold_vx_next
            gold_vy0 = gold_vy_next
            
            # 计算并保存金原子核位移
            displacement = np.sqrt(gold_x_next ** 2 + gold_y_next ** 2)
            displacements.append(displacement)
            times.append(step * dt)
        
        # 计算散射角
        if len(alpha_x_vals) > 1:
            # 初始速度向量
            initial_vx = v0
            initial_vy = 0
            
            # 最终速度向量
            final_vx = alpha_vx0
            final_vy = alpha_vy0
            
            # 计算角度
            initial_angle = np.arctan2(initial_vy, initial_vx)
            final_angle = np.arctan2(final_vy, final_vx)
            scattering_angle = np.abs(final_angle - initial_angle)
            
            # 转换为度
            scattering_angle_deg = np.degrees(scattering_angle)
        else:
            scattering_angle_deg = 0
        
        return (
            np.array(alpha_x_vals),
            np.array(alpha_y_vals),
            np.array(gold_x_vals),
            np.array(gold_y_vals),
            np.array(displacements),
            np.array(times),
            scattering_angle_deg
        )
    
    def run_enhanced_simulation(self):
        """运行模拟并显示结果"""
        try:
            v0 = float(self.v0_input_enhanced.text())
            b = float(self.b_input_enhanced.text())
            n = self.num_particles_enhanced.value()
            mass_option = self.mass_combo.currentIndex()
            show_gold_trace = self.trace_checkbox.isChecked()
        except ValueError:
            self.status_label_enhanced.setText("错误: 请输入有效的数值")
            return
        
        # 更新状态
        self.status_label_enhanced.setText("计算中...")
        QApplication.processEvents()  # 更新UI
        
        # 清除之前的模拟
        if self.anim_enhanced is not None:
            self.anim_enhanced.event_source.stop()
        
        # 清除绘图
        self.ax_main_enhanced.clear()
        self.ax_displacement_enhanced.clear()
        self.ax_info_enhanced.clear()
        
        # 设置主图
        self.ax_main_enhanced.set_title(f"α粒子散射轨迹 (v_0={v0:.1e} m/s, b={b:.1e} m)", fontsize=16)
        self.ax_main_enhanced.set_xlabel("x (m)", fontsize=12)
        self.ax_main_enhanced.set_ylabel("y (m)", fontsize=12)
        self.ax_main_enhanced.grid(True, linestyle='--', alpha=0.7)
        self.ax_main_enhanced.set_xlim(-3e-13, 3e-13)
        self.ax_main_enhanced.set_ylim(-3e-13, 3e-13)
        self.ax_main_enhanced.set_aspect('equal')
        
        # 设置位移图
        self.ax_displacement_enhanced.set_title("金原子核位移随时间变化", fontsize=14)
        self.ax_displacement_enhanced.set_xlabel("时间 (×10^-21s)", fontsize=10)
        self.ax_displacement_enhanced.set_ylabel("位移 (m)", fontsize=10)
        self.ax_displacement_enhanced.grid(True, linestyle='--', alpha=0.7)
        
        # 设置信息图
        self.ax_info_enhanced.set_title("模拟信息", fontsize=14)
        self.ax_info_enhanced.axis('off')
        
        # 绘制金原子核初始位置
        self.ax_main_enhanced.plot(0, 0, 'ro', markersize=15, label='金原子核初始位置')
        
        # 生成碰撞参数范围
        b_values = np.linspace(-b, b, n)
        
        # 计算轨迹
        self.trajectories = []
        self.gold_trajectories = []
        self.displacements = []
        self.times = []
        self.scattering_angles = []
        
        for i, b_val in enumerate(b_values):
            result = self.compute_enhanced_trajectory(v0, b_val, mass_option)
            alpha_x, alpha_y, gold_x, gold_y, displacements, times, angle = result
            
            self.trajectories.append((alpha_x, alpha_y))
            self.gold_trajectories.append((gold_x, gold_y))
            self.displacements.append(displacements)
            self.times.append(times)
            self.scattering_angles.append(angle)
            
            # 绘制α粒子轨迹
            color = cm.viridis(i / len(b_values))
            self.ax_main_enhanced.plot(alpha_x, alpha_y, '-', color=color, alpha=0.7, linewidth=1.5,
                              label=f'α粒子 (b={b_val:.1e} m)')
            
            # 绘制金原子核轨迹
            if show_gold_trace:
                self.ax_main_enhanced.plot(gold_x, gold_y, '--', color=color, alpha=0.5, linewidth=1)
            
            # 绘制金原子核最终位置
            self.ax_main_enhanced.plot(gold_x[-1], gold_y[-1], 's', markersize=8, color=color,
                              markeredgecolor='k', label=f'金原子核最终位置 (b={b_val:.1e} m)')
            
            # 绘制位移图
            self.ax_displacement_enhanced.plot(times * 1e21, displacements, '-', color=color,
                                      label=f'b={b_val:.1e} m')
        
        # 添加图例
        self.ax_main_enhanced.legend(loc='upper right', fontsize=8)
        self.ax_displacement_enhanced.legend(loc='upper right', fontsize=8)
        
        # 创建动画对象
        self.alpha_lines = []
        self.alpha_dots = []
        self.gold_dots = []
        max_len = max(len(traj[0]) for traj in self.trajectories)
        
        for i, (alpha_x, alpha_y) in enumerate(self.trajectories):
            color = cm.viridis(i / len(self.trajectories))
            # α粒子轨迹和点
            line, = self.ax_main_enhanced.plot([], [], '-', color=color, alpha=0.7, linewidth=1.5)
            dot, = self.ax_main_enhanced.plot([], [], 'o', color=color, markersize=8)
            self.alpha_lines.append(line)
            self.alpha_dots.append(dot)
            
            # 金原子核点
            gold_dot, = self.ax_main_enhanced.plot([], [], 's', markersize=10, color=color, markeredgecolor='k')
            self.gold_dots.append(gold_dot)
        
        # 在信息图中添加文本信息
        info_text = (
            f"模拟参数:\n"
            f"初速度 v_0= {v0:.2e} m/s\n"
            f"最大碰撞参数 b = {b:.2e} m\n"
            f"粒子数量 = {n}\n"
            f"金原子核质量模式: {self.mass_combo.currentText()}\n\n"
            f"物理常数:\n"
            f"α粒子质量 = {m_alpha:.2e} kg\n"
            f"金原子核质量 = {m_gold if mass_option == 1 else '固定':.2e} kg\n"
            f"库仑常数 k = {k_coulomb:.2e} N·m^2/C^2\n"
            f"元电荷 e = {e_charge:.2e} C\n\n"
            f"散射角:\n"
        )
        
        for i, angle in enumerate(self.scattering_angles):
            info_text += f"粒子 {i + 1}: {angle:.2f}°\n"
        
        self.ax_info_enhanced.text(0.05, 0.95, info_text,
                          fontsize=12, va='top',
                          bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # 更新函数
        def update(frame):
            max_displacement = 0
            
            for i in range(len(self.trajectories)):
                alpha_x, alpha_y = self.trajectories[i]
                gold_x, gold_y = self.gold_trajectories[i]
                
                if frame < len(alpha_x):
                    # 更新α粒子轨迹和位置
                    self.alpha_lines[i].set_data(alpha_x[:frame + 1], alpha_y[:frame + 1])
                    self.alpha_dots[i].set_data([alpha_x[frame]], [alpha_y[frame]])
                    
                    # 更新金原子核位置
                    self.gold_dots[i].set_data([gold_x[frame]], [gold_y[frame]])
                    
                    # 计算当前位移
                    displacement = np.sqrt(gold_x[frame] ** 2 + gold_y[frame] ** 2)
                    if displacement > max_displacement:
                        max_displacement = displacement
            
            # 更新位移标签
            self.displacement_label.setText(f"金原子核最大位移: {max_displacement:.2e} m")
            
            return self.alpha_lines + self.alpha_dots + self.gold_dots
        
        # 创建动画
        self.anim_enhanced = FuncAnimation(
            self.figure_enhanced, update, frames=range(max_len),
            interval=20, blit=True, repeat=False
        )
        
        # 保存模拟历史
        self.simulation_history.append({
            'v0': v0,
            'b': b,
            'n': n,
            'mass_option': mass_option,
            'trajectories': self.trajectories,
            'gold_trajectories': self.gold_trajectories,
            'displacements': self.displacements,
            'times': self.times,
            'angles': self.scattering_angles
        })
        
        # 更新状态
        self.status_label_enhanced.setText(f"模拟运行中 (历史记录 #{len(self.simulation_history)})")
        self.canvas_enhanced.draw()
    
    def reset_enhanced_simulation(self):
        """重置模拟"""
        if self.anim_enhanced is not None:
            self.anim_enhanced.event_source.stop()
            self.anim_enhanced = None
        
        # 清除绘图
        self.ax_main_enhanced.clear()
        self.ax_displacement_enhanced.clear()
        self.ax_info_enhanced.clear()
        
        # 重置主图
        self.ax_main_enhanced.set_title("α粒子与金原子核散射轨迹", fontsize=16)
        self.ax_main_enhanced.set_xlabel("x (m)", fontsize=12)
        self.ax_main_enhanced.set_ylabel("y (m)", fontsize=12)
        self.ax_main_enhanced.grid(True, linestyle='--', alpha=0.7)
        self.ax_main_enhanced.set_aspect('equal')
        
        # 重置位移图
        self.ax_displacement_enhanced.set_title("金原子核位移随时间变化", fontsize=14)
        self.ax_displacement_enhanced.set_xlabel("时间 (×10^-21s)", fontsize=10)
        self.ax_displacement_enhanced.set_ylabel("位移 (m)", fontsize=10)
        self.ax_displacement_enhanced.grid(True, linestyle='--', alpha=0.7)
        
        # 重置信息图
        self.ax_info_enhanced.set_title("模拟信息", fontsize=14)
        self.ax_info_enhanced.axis('off')
        
        # 重置标签
        self.displacement_label.setText("金原子核位移: 0 m")
        self.status_label_enhanced.setText("已重置")
        
        # 重绘画布
        self.canvas_enhanced.draw()

# 启动应用
if __name__ == "__main__":
    app = QApplication(sys.argv)

    # 设置全局字体
    font = QFont("Microsoft YaHei", 14)  # 字体
    app.setFont(font)
    
    win = RutherfordScatteringApp()
    win.show()
    sys.exit(app.exec_())
