#!/usr/bin/env python3

import math
import os
from datetime import datetime
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, HistoryPolicy
try:
    from rclpy.executors import ExternalShutdownException
except ImportError:                                  # older ROS 2 releases
    class ExternalShutdownException(Exception):
        pass
from geometry_msgs.msg import PoseStamped, TwistStamped, Vector3
from sensor_msgs.msg import Imu, Range, MagneticField, FluidPressure
from mavros_msgs.msg import AttitudeTarget, State, StatusEvent, StatusText, OpticalFlow
from mavros_msgs.srv import SetMode, CommandBool, CommandTOL, CommandLong
from rcl_interfaces.srv import SetParameters
from rcl_interfaces.msg import Parameter as RclParameter, ParameterValue, ParameterType

# ---------------- reference: edit here, or live with `ros2 param set /lqr_mavros ref_z 3.0` ----------------
REF_X = 0.0      # m   forward of the start point   (0 = hold where the node started)
REF_Y = 0.0      # m   left of the start point      (0 = hold where the node started)
REF_Z = 1.5      # m   height above home            (default 2 m)
REF_YAW = 0.0    # rad relative to the start heading (0 = keep the starting heading)
ALIGN_HEADING = True

# ---------------- mission selection (or: --ros-args -p mission:=SQUARE) ----------------
#   'HOLD'     hold the reference above forever (no landing)
#   'LINE'     LINE_LENGTH m straight forward, settle, land
#   'SQUARE'   SQUARE_SIDE m square: forward, left, back, right (the nose keeps pointing the same way), land
#   'CIRCLE'   CIRCLE_TURNS circle(s) curving left or right, settle, land
#   'PICKUP'   forward, hover, land on the package, close the gripper, take off again, sideways, settle, land
#   'DELIVERY' close the gripper, forward + left, land, open the gripper (release), take off, fly home, land
MISSION = 'SQUARE'
LINE_LENGTH = 1.0          # m
SQUARE_SIDE = 0.5          # m
CIRCLE_RADIUS = 0.6        # m
CIRCLE_SPEED = 0.10        # m/s along the circle (keep it near REF_SPEED: the LQR misbehaves when the reference runs fast)
CIRCLE_DIRECTION = 1       # +1 = curve to the left (counter-clockwise from above), -1 = to the right
CIRCLE_TURNS = 1.0
PICKUP_FORWARD = 1.0       # m forward to the pickup spot (the package is there)
PICKUP_SIDE = 0.5          # m sideways after the pickup: + = left, - = right
PICKUP_HOLD_TIME = 2.0     # s to hover over the package before landing on it
PICKUP_GRIP_TIME = 3.0     # s to let the servo close on the package before taking off again
DELIVERY_FORWARD = 1.0     # m forward to the drop point
DELIVERY_LEFT = 0.5        # m left (+) / right (-) to the drop point

# ---------------- slow reference + waypoint hold logic (copied from servo_whole.py) ----------------
REF_SPEED = 0.10     # m/s  how fast the LQR REFERENCE moves between waypoints (slow keeps the LQR happy)
REF_SPEED_Z = 0.10   # m/s  same, for altitude changes
HOLD_TIME = 1.0      # s hold at the end (and at the drop point) before landing
WP_TOL = 0.5         # m, distance to the leg's destination
WP_DWELL = 2.0       # s inside tolerance before moving on
WP_STILL = 0.15      # m, max drift allowed during dwell
WP_TIMEOUT = 20.0    # s, max settle time per leg (counted after the reference has arrived)

# ---------------- gripper (same values and logic as servo_drop_ftm.py) ----------------
USE_GRIPPER = True          # False = never touch the servo (plain trajectory tests)
SERVO_NUM = 9               # Pixhawk 2.4.8 AUX OUT 1 = servo output 9; set SERVO9_FUNCTION = 0 on the FCU
SERVO_HOLD_PWM = 1900       # us, arm closed / payload secured  <-- VERIFY on the bench
SERVO_RELEASE_PWM = 1700    # us, arm open / payload released
SERVO_START_SETTLE = 2.0    # s to let the initially closed servo finish moving (DELIVERY)
PAYLOAD_TIME = 2.0          # s to give the servo to open before taking off again
PAYLOAD_TRIES = 3           # how many times a command is re-sent if the FCU does not accept it
RELEASE_MAX_HEIGHT = 1.0    # m: release / grip only if the rangefinder reads below this

# ---------------- MAVROS setpoint_raw thrust scaling ----------------
# Same as:  ros2 param set /mavros/setpoint_raw thrust_scaling 1.0
# Set by this node before anything else; it will not arm or take off until MAVROS confirms it.
THRUST_SCALING = 1.0
THRUST_SCALING_TIMEOUT = 15.0   # s to wait for MAVROS to accept it, then abort (nothing has armed yet)

# ---------------- logging ----------------
RAW_LOG_HZ = 20.0           # rows per second in the raw sensor reading log
DONE_LINGER = 3.0           # s the node keeps logging after the mission ended, then shuts down

# ---------------- gains (MATLAB output) ----------------
K = np.array([[0,       0,      0.2582, 0,      0,      0,      0,      0,       0.8890, 0,      0,      0],
              [0,      -0.2582 * 0.2, 0,      0.9447, 0,      0,      0,     -0.2390,  0,      0.2055, 0,      0],
              [0.2582 * 0.2,  0,      0,      0,      1.0028, 0,      0.2453, 0,       0,      0,      0.2277, 0],
              [0,       0,      0,      0,      0,      0.0468, 0,      0,       0,      0,      0,      0.0586]], float)
NBAR = np.array([[0,      0,       0.2582, 0],
                 [0,     -0.2582 * 0.2,  0,      0],
                 [0.2582 * 0.2, 0,       0,      0],
                 [0,      0,       0,      0.0468]], float)


def quat_to_euler(x, y, z, w):
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class LqrMavros(Node):
    def __init__(self):
        super().__init__("lqr_mavros")
        d = self.declare_parameter
        d("ref_x", REF_X); d("ref_y", REF_Y); d("ref_z", REF_Z); d("ref_yaw", REF_YAW)
        d("mass", 1.516)                  # kg (add payload here)
        d("ixx", 0.018439291)             # kg m^2
        d("iyy", 0.022151857)
        d("izz", 0.02879306)
        d("hover_thrust", 0.51)           # = MOT_THST_HOVER on the FCU (SITL default 0.35)
        d("rate_dt", 0.02)                # s, torque->rate gain; main tuning knob, start small
        d("max_rate", 2.0)                # rad/s clamp on commanded body rates
        d("thrust_min", 0.10)
        d("thrust_max", 0.90)
        d("loop_hz", 50.0)
        d("max_age", 0.2)                 # s, max allowed age of pose/velocity/gyro data
        d("takeoff_alt", 1.0)             # m, takeoff height requested through MAVROS
        d("takeover_delay", 10.0)          # s after the takeoff command is accepted, then the LQR takes over
        d("mission", MISSION)
        d("ref_speed", REF_SPEED)
        d("ref_speed_z", REF_SPEED_Z)
        d("use_gripper", USE_GRIPPER)

        self.pos = self.vel = self.gyro = self.q = None
        self.t_pose = self.t_vel = self.t_imu = None
        self.start = None                 # [x y yaw] ENU captured when the LQR took over
        self.fcu = State()
        self.phase = "INIT"               # INIT -> TAKEOFF -> CLIMB -> LQR -> LAND -> (SERVO -> TAKEOFF ...) -> DONE
        self.busy = False                 # a service request is in flight
        self.t_busy = 0.0
        self.t_retry = 0.0
        self.t_takeoff = 0.0
        self.t_done = 0.0
        self.t0 = self.now()

        self.mission = str(self.get_parameter("mission").value).strip().upper()
        if self.mission not in ("HOLD", "LINE", "SQUARE", "CIRCLE", "PICKUP", "DELIVERY"):
            raise ValueError("mission must be HOLD, LINE, SQUARE, CIRCLE, PICKUP or DELIVERY, not '%s'" % self.mission)
        self.use_gripper = bool(self.get_parameter("use_gripper").value)
        L, S = LINE_LENGTH, SQUARE_SIDE
        pt = lambda px, py: ("POS", px, py)
        # legs (x forward, y left) in metres, relative to where the LQR last took over. Same order as servo_drop_ftm.py.
        missions = {
            "HOLD":     [],
            "LINE":     [pt(0, 0), pt(L, 0)],
            "SQUARE":   [pt(0, 0), pt(S, 0), pt(S, S), pt(0, S), pt(0, 0), pt(0, 0)],
            "CIRCLE":   [pt(0, 0), ("CIRCLE",), pt(0, 0)],
            "PICKUP":   [pt(0, 0), pt(PICKUP_FORWARD, 0), ("PICKUP",), pt(0, 0), pt(0, PICKUP_SIDE), pt(0, PICKUP_SIDE)],
            "DELIVERY": [pt(0, 0), pt(DELIVERY_FORWARD, 0), pt(DELIVERY_FORWARD, DELIVERY_LEFT),
                         ("DROP",), ("HOME",), ("HOME",)],
        }
        self.legs = missions[self.mission]
        self.leg = 0
        self.ref_cur = None               # [x y z yaw] reference actually fed to the LQR (moves slowly)
        self.ref_tgt = None               # [x y z yaw] where it is heading (current waypoint)
        self.dwell_start = None
        self.dwell_pos = (0.0, 0.0, 0.0)
        self.t_ramp_done = None
        self.t_hold = None
        self.t_last = None
        self.t_leg = 0.0
        self.circle_origin = np.zeros(2)
        self.land_accepted = False
        self.t_land_ok = 0.0
        self.land_purpose = "FINAL"       # why we are landing: FINAL / DROP / PICKUP
        self.home_xy = None               # EKF x, y where the first takeoff started
        self.z0 = 0.0

        # gripper state
        self.servo_pwm = float("nan")     # last PWM sent to the payload servo
        self.servo_ack = None             # None = no reply yet, True/False = FCU answer
        self.servo_sent = False
        self.servo_tries = 0
        self.t_servo = 0.0
        self.servo_action = "RELEASE"     # RELEASE (DROP) or GRIP (PICKUP) while in the SERVO phase
        self.arm_servo_done = False       # servo start position sent after arming?
        self.start_servo_sent = False
        self.servo_at_arming = SERVO_RELEASE_PWM if self.mission == "PICKUP" else SERVO_HOLD_PWM
        self.vel_body = (float("nan"),) * 3
        self.vel_local = (float("nan"),) * 3

        # ---- Flight logging (same layout as servo_drop_ftm.py, plus an LQR controller log) ----
        log_dir = os.path.expanduser("~/flight_logs")
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + self.mission
        self.log_path = os.path.join(log_dir, "pose_lqr_%s.csv" % ts)
        self.log_file = open(self.log_path, "w", buffering=1)
        self.log_file.write("t_s,phase,mission,leg,mode,armed,x,y,z,z_rel,yaw_deg,ref_x,ref_y,ref_z,servo_pwm,"
                            "vb_x,vb_y,vb_z,vl_x,vl_y,vl_z\n")
        self.ctrl_path = os.path.join(log_dir, "lqr_ctrl_%s.csv" % ts)
        self.ctrl_file = open(self.ctrl_path, "w", buffering=1)
        self.ctrl_file.write("t_s,x,y,z,roll,pitch,yaw,vx,vy,vz,p_used,q_used,r_used,gyro_p,gyro_q,gyro_r,"
                             "ref_x,ref_y,ref_z,ref_yaw,dF,Mx,My,Mz,thr_raw,thr,w_x,w_y,w_z,saturated,leg\n")
        self.event_log_path = os.path.join(log_dir, "status_events_%s.csv" % ts)
        self.event_file = open(self.event_log_path, "w", buffering=1)
        self.event_file.write("t_s,event_id,severity,name,text\n")
        self.text_log_path = os.path.join(log_dir, "statustext_%s.csv" % ts)
        self.text_file = open(self.text_log_path, "w", buffering=1)
        self.text_file.write("t_s,severity,text\n")
        self.last_sync = self.t0

        # Raw sensor readings: one table, RAW_LOG_HZ rows per second, same t_s clock as the pose log.
        # A blank cell means no new message arrived for that sensor since the previous row.
        self.raw_log_path = os.path.join(log_dir, "raw_sensor_reading_%s.csv" % ts)
        self.raw_file = open(self.raw_log_path, "w", buffering=1)
        flow_cols = ["flow_x", "flow_y", "comp_x", "comp_y", "quality", "gd_m", "rate_x", "rate_y"]
        self.raw_groups = {
            "gd":  ["fgd_range_m"],                                   # /optical_flow/ground_distance
            "of":  ["of_" + c for c in flow_cols],                    # /optical_flow/raw/optical_flow
            "snd": ["snd_" + c for c in flow_cols],                   # /optical_flow/raw/send
            "rf":  ["rf_range_m"],                                    # /rangefinder/rangefinder
            "mag": ["mag_x_uT", "mag_y_uT", "mag_z_uT", "mag_norm_uT"],   # /imu/mag
            "sp":  ["static_press_Pa"],                               # /imu/static_pressure
            "dp":  ["diff_press_Pa"],                                 # /imu/diff_pressure
        }
        header = ["t_s", "phase"] + [c for cols in self.raw_groups.values() for c in cols]
        self.raw_file.write(",".join(header) + "\n")
        self.raw_latest = {}      # newest value of every column
        self.raw_fresh = set()    # sensor groups that received a message since the last row

        self.create_subscription(PoseStamped, "/mavros/local_position/pose", self.on_pose, qos_profile_sensor_data)
        self.create_subscription(TwistStamped, "/mavros/local_position/velocity_local", self.on_vel, qos_profile_sensor_data)
        self.create_subscription(Imu, "/mavros/imu/data", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(State, "/mavros/state", lambda m: setattr(self, "fcu", m), 10)

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
        self.create_subscription(StatusEvent, "/mavros/status_event", self.status_event_cb, qos)
        self.create_subscription(StatusText, "/mavros/statustext/recv", self.statustext_cb, qos)
        self.create_subscription(TwistStamped, "/mavros/local_position/velocity_body", self.vel_body_cb, qos)
        self.create_subscription(TwistStamped, "/mavros/local_position/velocity_local", self.vel_local_cb, qos)
        self.raw_subs = [
            self.create_subscription(Range, "/mavros/optical_flow/ground_distance", self.raw_gd_cb, qos),
            self.create_subscription(OpticalFlow, "/mavros/optical_flow/raw/optical_flow",
                                     lambda m: self.raw_flow_cb("of", m), qos),
            self.create_subscription(OpticalFlow, "/mavros/optical_flow/raw/send",
                                     lambda m: self.raw_flow_cb("snd", m), qos),
            self.create_subscription(Range, "/mavros/rangefinder/rangefinder", self.raw_rf_cb, qos),
            self.create_subscription(MagneticField, "/mavros/imu/mag", self.raw_mag_cb, qos),
            self.create_subscription(FluidPressure, "/mavros/imu/static_pressure",
                                     lambda m: self.raw_press_cb("sp", m), qos),
            self.create_subscription(FluidPressure, "/mavros/imu/diff_pressure",
                                     lambda m: self.raw_press_cb("dp", m), qos),
        ]
        self.pub = self.create_publisher(AttitudeTarget, "/mavros/setpoint_raw/attitude", 10)
        self.cli_mode = self.create_client(SetMode, "/mavros/set_mode")
        self.cli_arm = self.create_client(CommandBool, "/mavros/cmd/arming")
        self.cli_takeoff = self.create_client(CommandTOL, "/mavros/cmd/takeoff")
        self.cli_servo = self.create_client(CommandLong, "/mavros/cmd/command")
        self.cli_param = self.create_client(SetParameters, "/mavros/setpoint_raw/set_parameters")
        self.thrust_scaling_ok = False
        self.thrust_scaling_busy = False
        self.create_timer(1.0 / self.get_parameter("loop_hz").value, self.loop)
        self.create_timer(0.2, self.sequence)
        self.create_timer(0.1, self.log_cb)
        self.create_timer(1.0 / RAW_LOG_HZ, self.raw_log_cb)
        self.get_logger().info("Logging to %s/ (pose_lqr, lqr_ctrl, status_events, statustext, raw_sensor_reading)" % log_dir)
        self.get_logger().info("LQR node up. Mission: %s. Sequence: GUIDED -> arm -> takeoff -> LQR." % self.mission)

    # ---------- callbacks ----------
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_pose(self, m):
        p, o = m.pose.position, m.pose.orientation
        self.pos = np.array([p.x, p.y, p.z])
        self.q = (o.x, o.y, o.z, o.w)
        self.t_pose = self.now()

    def on_vel(self, m):
        v = m.twist.linear
        self.vel = np.array([v.x, v.y, v.z])
        self.t_vel = self.now()

    def on_imu(self, m):
        w = m.angular_velocity
        self.gyro = np.array([w.x, w.y, w.z])
        self.t_imu = self.now()

    def vel_body_cb(self, msg):
        v = msg.twist.linear
        self.vel_body = (v.x, v.y, v.z)

    def vel_local_cb(self, msg):
        v = msg.twist.linear
        self.vel_local = (v.x, v.y, v.z)

    def status_event_cb(self, msg):
        if self.event_file is not None:
            text = getattr(msg, "text", "").replace(",", " ")
            self.event_file.write("%.2f,%s,%s,%s,%s\n" % (self.now() - self.t0, getattr(msg, "event_id", 0),
                                                         getattr(msg, "severity", 0), getattr(msg, "name", ""), text))

    def statustext_cb(self, msg):
        if self.text_file is not None:
            text = getattr(msg, "text", "").replace(",", " ")
            self.text_file.write("%.2f,%s,%s\n" % (self.now() - self.t0, getattr(msg, "severity", 0), text))

    # ---- raw sensor reading callbacks: just remember the newest values ----
    def raw_gd_cb(self, msg):
        self.raw_latest["fgd_range_m"] = msg.range
        self.raw_fresh.add("gd")

    def raw_flow_cb(self, prefix, msg):
        self.raw_latest.update({
            "%s_flow_x" % prefix: msg.flow.x, "%s_flow_y" % prefix: msg.flow.y,
            "%s_comp_x" % prefix: msg.flow_comp_m.x, "%s_comp_y" % prefix: msg.flow_comp_m.y,
            "%s_quality" % prefix: msg.quality, "%s_gd_m" % prefix: msg.ground_distance,
            "%s_rate_x" % prefix: msg.flow_rate.x, "%s_rate_y" % prefix: msg.flow_rate.y,
        })
        self.raw_fresh.add(prefix)

    def raw_rf_cb(self, msg):
        self.raw_latest["rf_range_m"] = msg.range
        self.raw_fresh.add("rf")

    def raw_mag_cb(self, msg):
        # MAVROS multiplies the FCU's milligauss reading by 1000 and labels it Tesla, so the
        # published number is milligauss * 1000. milligauss * 0.1 = microtesla, hence * 1e-4.
        x = msg.magnetic_field.x * 1e-4
        y = msg.magnetic_field.y * 1e-4
        z = msg.magnetic_field.z * 1e-4
        self.raw_latest.update({"mag_x_uT": x, "mag_y_uT": y, "mag_z_uT": z,
                                "mag_norm_uT": math.sqrt(x * x + y * y + z * z)})
        self.raw_fresh.add("mag")

    def raw_press_cb(self, group, msg):
        col = "static_press_Pa" if group == "sp" else "diff_press_Pa"
        self.raw_latest[col] = msg.fluid_pressure
        self.raw_fresh.add(group)

    def raw_log_cb(self):
        if self.raw_file is None:
            return
        row = ["%.2f" % (self.now() - self.t0), self.phase]
        for group, cols in self.raw_groups.items():
            for col in cols:
                v = self.raw_latest.get(col)
                row.append("%.8g" % v if (group in self.raw_fresh and v is not None) else "")
        self.raw_fresh.clear()
        self.raw_file.write(",".join(row) + "\n")

    def leg_name(self):
        if self.mission == "HOLD":
            return "HOLD"
        if self.leg >= len(self.legs):
            return "END"
        return "%d:%s" % (self.leg, self.legs[self.leg][0])

    def log_cb(self):
        """Pose log at 10 Hz (all phases, so takeoff, landing and the gripper are on the same clock)."""
        if self.pos is None or self.q is None or self.log_file is None:
            return
        t = self.now() - self.t0
        p = self.pos
        yaw = math.degrees(quat_to_euler(*self.q)[2])
        r = self.ref_cur if self.ref_cur is not None else (float("nan"),) * 4
        self.log_file.write(
            "%.2f,%s,%s,%s,%s,%d,%.3f,%.3f,%.3f,%.3f,%.1f,%.3f,%.3f,%.3f,%.0f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n" % (
                t, self.phase, self.mission, self.leg_name(), self.fcu.mode, int(bool(self.fcu.armed)),
                p[0], p[1], p[2], p[2] - self.z0, yaw, r[0], r[1], r[2], self.servo_pwm,
                *self.vel_body, *self.vel_local))
        if self.now() - self.last_sync > 1.0:
            for f in (self.log_file, self.ctrl_file, self.event_file, self.text_file, self.raw_file):
                if f is not None:
                    f.flush()
                    os.fsync(f.fileno())
            self.last_sync = self.now()

    def log_ctrl(self, t, x, R, u, thr_raw, thr, w, sat):
        """One row per control step: what the LQR saw, what it asked for, what was sent."""
        if self.ctrl_file is None:
            return
        row = [t - self.t0] + list(x) + list(self.gyro) + list(R) + list(u) + [thr_raw, thr] + list(w)
        self.ctrl_file.write(",".join("%.5f" % v for v in row) + ",%d,%s\n" % (int(sat), self.leg_name()))

    def close_logs(self):
        for f in (self.log_file, self.ctrl_file, self.event_file, self.text_file, self.raw_file):
            if f is not None:
                f.flush()
                os.fsync(f.fileno())
                f.close()
        self.log_file = self.ctrl_file = self.event_file = self.text_file = self.raw_file = None

    # ---------- gripper (MAV_CMD_DO_SET_SERVO through MAVROS) ----------
    def set_servo(self, pwm, why):
        """Put servo output SERVO_NUM at `pwm` microseconds. Returns False if the service is not ready yet."""
        if not self.cli_servo.service_is_ready():
            return False
        req = CommandLong.Request()
        req.broadcast = False
        req.command = 183                 # MAV_CMD_DO_SET_SERVO
        req.confirmation = 0
        req.param1 = float(SERVO_NUM)
        req.param2 = float(pwm)
        self.servo_ack = None
        self.servo_pwm = float(pwm)
        self.cli_servo.call_async(req).add_done_callback(self.servo_done_cb)
        self.get_logger().info("Servo %d -> %d us (%s)." % (SERVO_NUM, pwm, why))
        return True

    def servo_done_cb(self, future):
        try:
            res = future.result()
            self.servo_ack = bool(res.success)
            self.get_logger().info("Servo command result: success=%s, result=%s" % (res.success, res.result))
        except Exception as e:
            self.servo_ack = False
            self.get_logger().error("Servo command failed: %s" % e)

    def finish(self, why, error=False):
        """End of the node's work: logs keep running for DONE_LINGER seconds, then the node shuts down."""
        if self.phase == "DONE":
            return
        (self.get_logger().error if error else self.get_logger().info)(why)
        self.phase = "DONE"
        self.t_done = self.now()

    # ---------- takeoff sequence (MAVROS services) ----------
    def call(self, client, req, tag):
        if not client.service_is_ready():
            self.get_logger().warn("service for '%s' not available yet" % tag, throttle_duration_sec=2.0)
            return
        self.busy, self.t_busy = True, self.now()
        fut = client.call_async(req)
        fut.add_done_callback(lambda f, tag=tag: self.on_result(tag, f))

    def on_result(self, tag, fut):
        self.busy = False
        try:
            res = fut.result()
        except Exception as e:
            self.get_logger().warn("%s call failed: %s" % (tag, e))
            self.t_retry = self.now() + 2.0
            return
        ok = res.mode_sent if tag == "set_mode" else res.success
        self.get_logger().info("%s -> %s" % (tag, "accepted" if ok else "REJECTED, will retry"))
        if not ok:
            self.t_retry = self.now() + 2.0
        elif tag == "takeoff":
            self.phase, self.t_takeoff = "CLIMB", self.now()
        else:
            self.t_retry = self.now() + 1.0        # give the FCU state a moment to update
            if tag == "set_mode" and self.phase == "LAND":
                self.land_accepted, self.t_land_ok = True, self.now()

    def begin_land(self, purpose):
        self.land_purpose = purpose
        self.land_accepted = False
        self.t_retry = 0.0
        self.phase = "LAND"

    def on_landed(self):
        if self.land_purpose == "DROP":
            self.servo_action = "RELEASE"
        elif self.land_purpose == "PICKUP":
            self.servo_action = "GRIP"
        else:
            self.finish("Mission complete. Landed and disarmed.")
            return
        self.servo_sent = False
        self.servo_tries = 0
        self.phase = "SERVO"
        self.get_logger().info("Landed. Gripper: %s." % self.servo_action)

    def resume_after_servo(self):
        """Gripper done while landed: take off again (GUIDED, arm, takeoff), the LQR takes over again, next leg."""
        self.get_logger().info("Gripper step done. Taking off again.")
        self.servo_at_arming = SERVO_HOLD_PWM        # keep it closed from now on
        self.leg += 1                                # carry on with the leg after DROP / PICKUP
        self.start = None                            # the new takeoff point is the new start point
        self.arm_servo_done = False
        self.busy = False
        self.t_retry = 0.0
        self.phase = "TAKEOFF"

    def run_servo_phase(self, now):
        if not self.use_gripper:
            self.resume_after_servo()
            return
        release = self.servo_action == "RELEASE"
        pwm = SERVO_RELEASE_PWM if release else SERVO_HOLD_PWM
        wait = PAYLOAD_TIME if release else PICKUP_GRIP_TIME
        what = "release package" if release else "grip package"
        if not self.servo_sent:
            height = self.raw_latest.get("rf_range_m")   # rangefinder, m (None = no reading yet)
            if height is not None and height > RELEASE_MAX_HEIGHT:
                self.finish("Disarmed but the rangefinder reads %.2f m, so the drone is not on the ground. "
                            "Gripper NOT moved." % height, error=True)
            elif self.set_servo(pwm, what):
                self.servo_sent, self.servo_tries, self.t_servo = True, 1, now
        elif self.servo_ack is False and self.servo_tries < PAYLOAD_TRIES and now - self.t_servo > 1.0:
            self.get_logger().warn("Gripper command was not accepted; retrying.")
            if self.set_servo(pwm, what + " (retry)"):
                self.servo_tries += 1
                self.t_servo = now
        elif now - self.t_servo >= wait:
            if self.servo_ack is True:
                self.resume_after_servo()
            else:
                self.finish("Gripper command was not confirmed by the flight controller. Staying on the ground; "
                            "will not take off again.", error=True)

    def set_thrust_scaling(self):
        """ros2 param set /mavros/setpoint_raw thrust_scaling THRUST_SCALING (retried until confirmed)."""
        if self.thrust_scaling_busy or not self.cli_param.service_is_ready():
            return
        p = RclParameter()
        p.name = "thrust_scaling"
        p.value = ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(THRUST_SCALING))
        req = SetParameters.Request()
        req.parameters = [p]
        self.thrust_scaling_busy = True

        def done(fut):
            self.thrust_scaling_busy = False
            try:
                ok = fut.result().results[0].successful
                reason = fut.result().results[0].reason
            except Exception as e:
                ok, reason = False, str(e)
            if ok:
                self.thrust_scaling_ok = True
                self.get_logger().info("MAVROS setpoint_raw thrust_scaling = %.2f (confirmed)." % THRUST_SCALING)
            else:
                self.get_logger().warn("thrust_scaling not accepted (%s); retrying." % reason)
        self.cli_param.call_async(req).add_done_callback(done)

    def run_init(self, now):
        """Before the first takeoff: set MAVROS thrust_scaling, then put the gripper in its start position."""
        if not self.thrust_scaling_ok:
            self.set_thrust_scaling()
            if now - self.t0 > THRUST_SCALING_TIMEOUT:
                self.finish("Could not set /mavros/setpoint_raw thrust_scaling within %.0f s. Not arming."
                            % THRUST_SCALING_TIMEOUT, error=True)
            else:
                self.get_logger().warn("waiting to set thrust_scaling on /mavros/setpoint_raw",
                                       throttle_duration_sec=2.0)
            return
        if not self.fcu.connected:
            self.get_logger().warn("waiting for FCU connection", throttle_duration_sec=2.0)
            return
        if not self.use_gripper:
            self.phase = "TAKEOFF"
        elif self.mission == "DELIVERY":
            # Close the gripper before arming. A MAVLink ACK confirms acceptance, not the physical jaw
            # position; the settle delay allows the movement.
            if not self.start_servo_sent:
                if self.set_servo(SERVO_HOLD_PWM, "close and secure package before takeoff"):
                    self.start_servo_sent, self.servo_tries, self.t_servo = True, 1, now
            elif self.servo_ack is False and self.servo_tries < PAYLOAD_TRIES and now - self.t_servo > 1.0:
                self.get_logger().warn("Initial close command was rejected; retrying.")
                if self.set_servo(SERVO_HOLD_PWM, "retry initial package grip"):
                    self.servo_tries += 1
                    self.t_servo = now
            elif self.servo_ack is True and now - self.t_servo >= SERVO_START_SETTLE:
                self.get_logger().info("Initial servo-close accepted; proceeding to GUIDED.")
                self.arm_servo_done = True            # already in its start position
                self.phase = "TAKEOFF"
            elif self.servo_ack is False and self.servo_tries >= PAYLOAD_TRIES and now - self.t_servo > 1.0:
                self.finish("Could not get FCU acceptance for the initial servo close. Aborting before takeoff.", error=True)
        else:
            self.set_servo(self.servo_at_arming, "servo start position")
            self.arm_servo_done = True                # no second command at arming
            self.phase = "TAKEOFF"

    def sequence(self):
        P = self.get_parameter
        now = self.now()
        if self.phase == "DONE":
            if now - self.t_done > DONE_LINGER and rclpy.ok():
                self.get_logger().info("Shutting down node; logs are being closed.")
                rclpy.shutdown()
            return
        if self.phase == "INIT":
            self.run_init(now)
            return
        if self.phase == "SERVO":
            self.run_servo_phase(now)
            return
        if self.phase == "LAND":
            if self.fcu.mode == "LAND":
                if not self.fcu.armed:
                    self.get_logger().info("Landed and disarmed.")
                    self.on_landed()
                else:
                    self.get_logger().info("LAND mode active, descending...", throttle_duration_sec=2.0)
            elif self.land_accepted and now - self.t_land_ok > 3.0:
                self.get_logger().warn("Mode left LAND (pilot?). Node idle.")
                self.finish("Pilot took over during landing; the node stops.")
            elif (not self.land_accepted and not (self.busy and now - self.t_busy < 5.0)
                  and now >= self.t_retry):
                req = SetMode.Request()
                req.custom_mode = "LAND"
                self.call(self.cli_mode, req, "set_mode")
            return
        if self.phase == "LQR":
            return
        if self.phase == "CLIMB":
            if now - self.t_takeoff >= P("takeover_delay").value:
                self.phase = "LQR"
                self.get_logger().info("LQR TAKING OVER NOW")
            return
        if not self.fcu.connected:
            self.get_logger().warn("waiting for FCU connection", throttle_duration_sec=2.0)
            return
        if (self.busy and now - self.t_busy < 5.0) or now < self.t_retry:
            return
        if self.fcu.mode != "GUIDED":
            req = SetMode.Request()
            req.custom_mode = "GUIDED"
            self.call(self.cli_mode, req, "set_mode")
            return
        if not self.fcu.armed:
            req = CommandBool.Request()
            req.value = True
            self.call(self.cli_arm, req, "arm")
            return
        if self.pos is not None and self.home_xy is None:      # first arming = home
            self.home_xy = self.pos[:2].copy()
            self.z0 = float(self.pos[2])
            self.get_logger().info("Home recorded at x=%.2f y=%.2f" % (self.home_xy[0], self.home_xy[1]))
        if self.use_gripper and not self.arm_servo_done:
            if self.set_servo(self.servo_at_arming, "servo start position"):
                self.arm_servo_done = True
        if self.pos is not None and self.pos[2] > 1.0:
            self.get_logger().info("already airborne -> LQR taking over now")
            self.phase = "LQR"
            return
        req = CommandTOL.Request()
        req.altitude = float(P("takeoff_alt").value)
        self.call(self.cli_takeoff, req, "takeoff")

    # ---------- mission: slowly moving reference + waypoint hold logic ----------
    def home_in_start_frame(self):
        """Where the first takeoff point is, in the (x forward, y left) frame of the current LQR start."""
        a = self.start[2] if ALIGN_HEADING else 0.0
        c, s = math.cos(a), math.sin(a)
        Rz = np.array([[c, s], [-s, c]])
        return Rz @ (self.home_xy - self.start[:2])

    def new_leg(self):
        P = self.get_parameter
        z, yaw = P("ref_z").value, P("ref_yaw").value
        self.dwell_start = None
        self.t_ramp_done = None
        self.t_leg = self.t_last
        if self.leg >= len(self.legs):
            return
        leg = self.legs[self.leg]
        kind = leg[0]
        if kind == "POS":
            self.ref_tgt = np.array([P("ref_x").value + leg[1], P("ref_y").value + leg[2], z, yaw])
        elif kind == "HOME":
            hx, hy = self.home_in_start_frame()
            self.ref_tgt = np.array([hx, hy, z, yaw])
        else:                                   # CIRCLE / DROP / PICKUP start from where the reference is
            self.ref_tgt = np.array([self.ref_cur[0], self.ref_cur[1], z, yaw])
            self.circle_origin = self.ref_cur[:2].copy()
        self.get_logger().info("Leg %d/%d: %s -> x=%.2f y=%.2f z=%.2f"
                               % (self.leg, len(self.legs) - 1, kind, *self.ref_tgt[:3]))

    def leg_done(self, t):
        self.get_logger().info("Completed leg %d" % self.leg)
        self.leg += 1
        if self.leg < len(self.legs):
            self.new_leg()
        else:
            self.get_logger().info("Mission complete! Holding for %.1f s, then landing." % HOLD_TIME)
            self.t_hold = t

    def move_z(self, dt):
        cur, tgt = self.ref_cur, self.ref_tgt
        dz = tgt[2] - cur[2]
        step_z = self.get_parameter("ref_speed_z").value * dt
        cur[2] = tgt[2] if abs(dz) <= step_z else cur[2] + math.copysign(step_z, dz)
        cur[3] = tgt[3]

    def move_ref(self, dt):
        cur, tgt = self.ref_cur, self.ref_tgt
        # move the reference toward the waypoint at a limited speed (straight line in x-y)
        d_xy = tgt[:2] - cur[:2]
        n_xy = float(np.hypot(d_xy[0], d_xy[1]))
        step = self.get_parameter("ref_speed").value * dt
        cur[:2] = tgt[:2] if n_xy <= step else cur[:2] + d_xy * (step / n_xy)
        self.move_z(dt)

    def update_reference(self, t, pos_xy, z):
        P = self.get_parameter
        dt = min(max(t - self.t_last, 0.0), 0.1)
        self.t_last = t
        if self.mission == "HOLD":
            self.ref_tgt = np.array([P("ref_x").value, P("ref_y").value, P("ref_z").value, P("ref_yaw").value])
            self.move_ref(dt)
            return
        if self.leg >= len(self.legs):                       # all legs done: hold, then land
            self.move_ref(dt)
            if t - self.t_hold >= HOLD_TIME:
                self.get_logger().info("Hold finished. Switching to LAND mode.")
                self.begin_land("FINAL")
            return
        kind = self.legs[self.leg][0]
        if kind == "CIRCLE":
            # the reference itself runs round the circle (same geometry as servo_drop_ftm.py): starts at the
            # reference, first moves forward, curves left (+1) or right (-1), is back at the start after 2*pi/w
            omega = CIRCLE_SPEED / CIRCLE_RADIUS
            t_circle = CIRCLE_TURNS * 2.0 * math.pi / omega
            tau = min(t - self.t_leg, t_circle)
            ang = omega * tau
            self.ref_cur[0] = self.circle_origin[0] + CIRCLE_RADIUS * math.sin(ang)
            self.ref_cur[1] = self.circle_origin[1] + CIRCLE_DIRECTION * CIRCLE_RADIUS * (1.0 - math.cos(ang))
            self.move_z(dt)
            if t - self.t_leg >= t_circle:
                self.leg_done(t)
            return
        self.move_ref(dt)
        if kind in ("DROP", "PICKUP"):                       # hover here, then land and work the gripper
            hold = PICKUP_HOLD_TIME if kind == "PICKUP" else HOLD_TIME
            if t - self.t_leg >= hold:
                self.get_logger().info("%s point: holding done. Switching to LAND mode." % kind)
                self.begin_land(kind)
            return
        cur, tgt = self.ref_cur, self.ref_tgt                # POS / HOME: dwell logic from servo_whole.py
        arrived = float(np.hypot(*(tgt[:2] - cur[:2]))) < 1e-9 and abs(tgt[2] - cur[2]) < 1e-9
        if not arrived:
            return                                           # still moving slowly toward the waypoint
        if self.t_ramp_done is None:
            self.t_ramp_done = t
        x, y = float(pos_xy[0]), float(pos_xy[1])
        dist_xy = math.hypot(tgt[0] - x, tgt[1] - y)
        dist_z = abs(tgt[2] - z)
        if dist_xy < WP_TOL and dist_z < WP_TOL:
            moved = math.sqrt((x - self.dwell_pos[0]) ** 2 + (y - self.dwell_pos[1]) ** 2
                              + (z - self.dwell_pos[2]) ** 2)
            if self.dwell_start is None or moved > WP_STILL:
                self.dwell_start = t
                self.dwell_pos = (x, y, z)
            settled = t - self.dwell_start >= WP_DWELL
        else:
            self.dwell_start = None
            settled = False
        timed_out = t - self.t_ramp_done > WP_TIMEOUT
        if settled or timed_out:
            if timed_out and not settled:
                self.get_logger().warn("Leg %d timeout (still %.2f m from the waypoint), moving on."
                                       % (self.leg, dist_xy))
            self.leg_done(t)

    # ---------- control ----------
    def loop(self):
        if self.phase != "LQR":
            return
        P = self.get_parameter
        t = self.now()
        ages = [float("inf") if s is None else t - s for s in (self.t_pose, self.t_vel, self.t_imu)]
        if any(a > P("max_age").value for a in ages):
            self.get_logger().warn(
                "stale state, not commanding: age[s] pose %.2f vel %.2f imu %.2f (limit %.2f)"
                % (*ages, P("max_age").value), throttle_duration_sec=2.0)
            return
        if not self.fcu.connected:
            self.get_logger().warn("FCU not connected, not commanding", throttle_duration_sec=2.0)
            return
        if not (self.fcu.armed and self.fcu.mode in ("GUIDED", "GUIDED_NOGPS")):
            self.get_logger().warn("Pilot took over or vehicle disarmed -> LQR stopped for good. Restart the node to run again.")
            self.finish("LQR stopped; the node shuts down.")
            return

        m, g = P("mass").value, 9.81
        phi, theta, yaw = quat_to_euler(*self.q)
        if self.start is None:
            self.start = np.array([self.pos[0], self.pos[1], yaw])
            self.get_logger().info("Start point %s" % np.round(self.start, 2))
            self.ref_cur = np.array([0.0, 0.0, self.pos[2], 0.0])   # the reference starts where the drone is
            self.t_last = t
            self.new_leg()

        # x, y relative to the start point and rotated to the start heading
        a = self.start[2] if ALIGN_HEADING else 0.0
        c, s = math.cos(a), math.sin(a)
        Rz = np.array([[c, s], [-s, c]])
        pos_xy = Rz @ (self.pos[:2] - self.start[:2])
        vel_xy = Rz @ self.vel[:2]
        psi = wrap(yaw - self.start[2])

        # ============ STATE VECTOR: zero an entry to switch that input off, negate to flip its sign ============
        x = np.zeros(12)
        x[0] = pos_xy[0] * 1.0          # x   forward of start heading (m)
        x[1] = pos_xy[1] * 1.0         # y   left of start heading (m)
        x[2] = self.pos[2]        # z   height above home (m), up +

        x[3] = phi * 1                # roll   (rad)
        x[4] = theta * 1             # pitch  (rad), nose-down +
        x[5] = psi * 1.0             # yaw    (rad), CCW +, relative to start

        x[6] = vel_xy[0] * 1.0          # vx  (m/s)
        x[7] = vel_xy[1] * 1.0         # vy  (m/s)
        x[8] = self.vel[2]        # vz  (m/s), up +

        x[9] = self.gyro[0] * 0.0       # p   (rad/s)
        x[10] = self.gyro[1] * 0.0     # q   (rad/s)
        x[11] = self.gyro[2] * 0.0     # r   (rad/s)

        # ============ REFERENCE VECTOR (moves slowly toward the current waypoint) ============
        self.update_reference(t, pos_xy, self.pos[2])
        if self.phase != "LQR":           # mission finished -> LAND requested, stop commanding
            return
        R = np.zeros(4)
        R[0] = self.ref_cur[0]    # x   (m)
        R[1] = self.ref_cur[1]    # y   (m)
        R[2] = self.ref_cur[2]    # z   (m)
        R[3] = self.ref_cur[3]    # yaw (rad)

        # ============ LQR ============
        u = NBAR @ R - K @ x

        # ============ OUTPUT (flip a sign here if a whole axis responds the wrong way) ============
        dF = u[0]
        Mx = u[1]
        My = u[2]
        Mz = u[3]

        # thrust: Newtons -> normalised throttle (linear around hover)
        thr_raw = P("hover_thrust").value * (m * g + dF) / (m * g)
        thr = float(np.clip(thr_raw, P("thrust_min").value, P("thrust_max").value))

        # torque -> angular acceleration -> body-rate setpoint
        alpha = np.array([Mx / P("ixx").value, My / P("iyy").value, Mz / P("izz").value])
        mr = P("max_rate").value
        w_raw = self.gyro + alpha * P("rate_dt").value
        w_cmd = np.clip(w_raw, -mr, mr)
        #w_raw = np.zeros(3)
        #w_cmd = np.zeros(3)




        alpha_x = Mx / P("ixx").value

        alpha_y = My / P("iyy").value

        alpha_z = Mz / P("izz").value

        w_cmd = np.array([
         self.gyro[0] * 0.0 + alpha_x * P("rate_dt").value,
         self.gyro[1] * 0.0 + alpha_y * P("rate_dt").value,
         self.gyro[2] * 0.0 + alpha_z * P("rate_dt").value
        ])

        w_cmd = np.clip(w_cmd, -mr, mr)



        msg = AttitudeTarget()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.type_mask = AttitudeTarget.IGNORE_ATTITUDE      # 0x80: use body rates + thrust
        msg.body_rate = Vector3(x=float(w_cmd[0]), y=float(w_cmd[1]), z=float(w_cmd[2]))
        msg.thrust = thr
        self.pub.publish(msg)
        self.log_ctrl(t, x, R, u, thr_raw, thr, w_cmd, bool(thr != thr_raw or np.any(w_cmd != w_raw)))

        f = lambda v: np.array2string(np.asarray(v), precision=2, suppress_small=True)
        self.get_logger().info(
            "STATE P %s ANG[deg] %s V %s W %s | REF %s | U dF %.2f Mx %.3f My %.3f Mz %.3f | thr %.3f (raw %.3f) rate[deg/s] %s%s" % (
                f(x[0:3]), f(np.degrees(x[3:6])), f(x[6:9]), f(x[9:12]), f(R),
                dF, Mx, My, Mz, thr, thr_raw, f(np.degrees(w_cmd)),
                "  SATURATED" if (thr != thr_raw or np.any(w_cmd != w_raw)) else ""),
            throttle_duration_sec=1.0)
        self.get_logger().info(
           f"Roll: phi={math.degrees(phi):.2f} deg | "
           f"gyro_p={self.gyro[0]:.3f} rad/s | "
           f"Mx={Mx:.4f} Nm | "
           f"w_raw_x={w_raw[0]:.3f} rad/s | "
           f"w_cmd_x={w_cmd[0]:.3f} rad/s"
         )

def main():
    rclpy.init()
    node = LqrMavros()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close_logs()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()