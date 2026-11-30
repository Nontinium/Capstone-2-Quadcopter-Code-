# Autonomous UAV Landing Detection for Hot-Arid Conditions

Source code for the BSc Capstone Design Project II (Fall 2026) at the University of Doha for Science and Technology (UDST).

**Team:** Abdul Hannan Ameer, Waleed Mahimi
**Supervisor:** Assoc. Prof. Dr. Salmiah Ahmad
**Co-supervisor:** Prof. Dr. Rabab Benotsmane

The project is an autonomous quadcopter for doorstep food delivery. It plans a route along real roads with A*, flies it under PID or LQR control through ArduPilot and MAVROS, finds the customer's landing pad with Wi-Fi Fine Timing Measurement (FTM), releases the package with a servo gripper, and returns home.

## Repository layout

| Folder | File | What it does |
|---|---|---|
| `trajectory_planning/` | `astar_osm_planner.py` | A* route planner on OpenStreetMap roads, executed in ArduPilot GUIDED mode through pymavlink (verified in ArduCopter SITL) |
| `lqr_controller/` | `LQR_synthesis.m` | MATLAB script: 12-state linear model, Q/R tuning, LQR gain K, reference pre-compensator N̄ and motor mixer |
| `lqr_controller/` | `lqr_deployment_node.py` | ROS 2 node that runs the LQR on the Raspberry Pi 5 and sends body rates and thrust to ArduPilot through MAVROS; includes the LINE, SQUARE, CIRCLE, PICKUP and DELIVERY missions |
| `delivery_mission/` | `delivery_mission_node.py` | ROS 2 delivery mission under ArduPilot's PID position control: take-off, waypoints, FTM pad alignment, landing, package release and return home |
| `ftm_landing_pad/ftm_esp32/` | `ftm_esp32.ino` | ESP32 firmware for the landing pad: FTM responders (pad corners) and the initiator (on the drone), with calibration and position solving |
| `ftm_landing_pad/` | `ftm_serial_bridge.py` | ROS 2 node that reads the ESP32 initiator over serial and publishes the drone's offset from the pad |
| `hmi/` | `quadcopter_hmi.py` | Live web dashboard (FastAPI + Plotly): position, attitude, LiDAR map and 3D trajectory |

## Requirements

- ROS 2 Jazzy with MAVROS, running on the flight computer (Raspberry Pi 5)
- ArduPilot (ArduCopter) on a Pixhawk 2.4.8
- MATLAB with the Control System Toolbox (for `LQR_synthesis.m`)
- Arduino IDE with the ESP32 board package, on ESP32-S2/S3/C3 boards that support FTM (for `ftm_esp32.ino`)
- Python packages: `numpy`, `shapely`, `pymavlink`, `pyserial`, `fastapi`, `uvicorn`

```bash
pip install numpy shapely pymavlink pyserial fastapi uvicorn
```

## Running

```bash
# Route planning only (needs an OSM export saved as doha_map.osm)
python3 trajectory_planning/astar_osm_planner.py --plan

# LQR flight (mission: HOLD, LINE, SQUARE, CIRCLE, PICKUP or DELIVERY)
python3 lqr_controller/lqr_deployment_node.py --ros-args -p mission:=SQUARE

# FTM bridge, then the PID delivery mission
python3 ftm_landing_pad/ftm_serial_bridge.py --ros-args -p serial_port:=/dev/ttyUSB0
python3 delivery_mission/delivery_mission_node.py --ros-args -p mission:=DELIVERY

# Live dashboard at http://<pi-address>:8000
python3 hmi/quadcopter_hmi.py
```

In `ftm_esp32.ino`, enable `ROLE_RESPONDER` (with a unique `RESPONDER_ID`) for each pad corner and `ROLE_INITIATOR` for the board on the drone.

## Safety

These scripts arm and fly a real aircraft. Test in SITL first, fly only in a safe, permitted area, and keep a pilot ready on the RC transmitter to take over.
