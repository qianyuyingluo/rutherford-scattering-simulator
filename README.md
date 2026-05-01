# Rutherford Scattering Simulator
卢瑟福散射仿真软件
A desktop simulation tool for Rutherford scattering experiments. The app provides several views for alpha-particle scattering, including trajectory animation, high-volume particle simulation with Pygame, scattering-law verification, and a mode where the gold nucleus can move.

## Features

- PyQt5 desktop interface with multiple simulation tabs
- Matplotlib trajectory visualization and animation
- Pygame-based simulation for large particle counts
- Numerical integration with SciPy
- Adjustable initial velocity, impact parameter, and particle count
- Rutherford scattering-law verification view

## Project Structure

```text
rutherford-scattering-simulator/
+-- README.md
`-- rutherford_scattering_simulator.py
```

## Requirements

- Python 3.8 or later
- NumPy
- Matplotlib
- PyQt5
- SciPy
- Pygame

Install dependencies:

```bash
pip install numpy matplotlib PyQt5 scipy pygame
```

## Usage

Run the application:

```bash
python rutherford_scattering_simulator.py
```

The program opens a desktop window with several tabs:

- `Fixed gold atom`: basic alpha-particle trajectory simulation with a stationary gold nucleus
- `Pygame simulation`: large-scale particle simulation
- `Scattering-law verification`: validates the scattering law without drawing every trajectory
- `Movable gold atom`: enhanced simulation where the gold nucleus can move

## Notes

- The application uses the `Qt5Agg` Matplotlib backend, so PyQt5 must be installed.
- The UI text in the original source is Chinese.
- If Chinese labels display incorrectly, make sure the source file is saved with the expected encoding and that a Chinese font such as SimHei is available on the system.
