#!/usr/bin/env python3
import math
import os
from datetime import datetime
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped, TwistStamped, PointStamped
from std_msgs.msg import Bool, UInt8, Float32MultiArray
from sensor_msgs.msg import Range, MagneticField, FluidPressure
from mavros_msgs.msg import State, PositionTarget, StatusEvent, StatusText, OpticalFlow
from mavros_msgs.srv import SetMode, CommandBool, CommandTOL, CommandLong

TAKEOFF_ALT = 1.5   # 2 meters up for takeoff
HOLD_TIME = 1.0     # Seconds to hold at the end before landing

# Waypoint acceptance criteria
WP_TOL = 0.5        # m, distance to the leg's destination (reference baseline)
WP_DWELL = 2.0      # s inside tolerance before moving on (reference baseline)
WP_STILL = 0.15     # m, max drift allowed during dwell (reference baseline)
WP_TIMEOUT = 20.0   # s, max time allowed per leg (reference baseline)

RAW_LOG_HZ = 20.0   # rows per second in the raw sensor reading log

# Trajectory to fly after takeoff. Exactly three choices, in this order:
#   'LINE'   - LINE_LENGTH metres straight forward
#   'SQUARE' - a SQUARE_SIDE metre square: forward, left, back, right (the nose keeps pointing the same way)
#   'CIRCLE' - a circle (settings below)
#   'DELIVERY' - close package at start, fly forward and left, release, return home, land
#   'PICKUP' - legacy pickup mission
# It can also be picked without editing the file:  ros2 run ... --ros-args -p mission:=SQUARE
MISSION = 'DELIVERY'
LINE_LENGTH = 1.0          # m
SQUARE_SIDE = 1.0          # m

# PICKUP mission
PICKUP_FORWARD = 1.0       # m forward to the pickup spot (the package is there)
PICKUP_SIDE = 0.5          # m sideways after the pickup: + = left, - = right
PICKUP_HOLD_TIME = 2.0     # s to hover over the package before landing on it
PICKUP_GRIP_TIME = 3.0     # s to let the servo close on the package before taking off again

DELIVERY_FORWARD = 1.0     # m forward to the drop point
DELIVERY_LEFT = 0.5        # m left (+) / right (-) to the drop point
SERVO_START_SETTLE = 2.0   # s to allow the initially closed servo to finish moving

# FTM landing alignment. FTM coordinates are in the fixed anchor-map frame.
# Set ftm_pad_x/y to the measured centre of the physical landing pad in that frame.
FTM_ALIGN_ENABLED = True
FTM_PAD_X = 0.5
FTM_PAD_Y = 0.5
FTM_ALIGN_TOL = 0.20          # m, radial distance from pad centre
FTM_MAX_CORRECTION = 0.25     # m, maximum body-relative correction per step
FTM_DATA_MAX_AGE = 0.75       # s, reject stale FTM position estimates
FTM_MIN_ANCHORS = 3
FTM_CORRECTION_TIMEOUT = 12.0 # s per correction; timeout stops alignment, not skip-ahead
FTM_STABLE_TIME = 1.5         # s continuously inside landing tolerance

# The circle is flown with a body-frame VELOCITY that turns at a steady rate while the nose
# keeps pointing the same way. A speed v on a radius r turns the velocity at w = v / r rad/s,
# and one full turn takes 2*pi*r / v seconds.
CIRCLE_RADIUS = 0.6        # m (ArduPilot may cap the speed, which makes the real circle smaller)
CIRCLE_SPEED = 0.2         # m/s along the circle
CIRCLE_DIRECTION = 1       # +1 = curve to the left (counter-clockwise from above), -1 = to the right
CIRCLE_TURNS = 1.0         # number of full circles
CIRCLE_BRAKE_TIME = 1.0    # s of zero velocity after the circle, before the final settle

# Payload servo on the Pixhawk 2.4.8 AUX pins (AUX OUT 1 = servo output 9).
# On the flight controller set SERVO9_FUNCTION = 0 (Disabled) so MAVLink may drive it.
SERVO_NUM = 9
# Bench test showed 1100 us OPENS the arm. 1900 for 'closed' is a GUESS: confirm it on the bench
# (and that it does not strain the mechanism) before flying.
SERVO_HOLD_PWM = 1900       # us, arm closed / payload secured  <-- VERIFY
SERVO_RELEASE_PWM = 1100    # us, arm open / payload released (confirmed on the bench)
PAYLOAD_TIME = 2.0          # s to give the servo to move before the node exits
PAYLOAD_TRIES = 3           # how many times to send the release command if it is not accepted
RELEASE_MAX_HEIGHT = 1.0    # m: after landing, release only if the rangefinder reads below this

# Stages
WAIT_FCU, START_SERVO, SET_GUIDED, ARM, TAKEOFF, CLIMB, SQUARE, HOLD, LAND, RELEASE, DONE, PICKUP_GRIP, DROP, FTM_ALIGN = range(14)
STAGE_NAMES = ['WAIT_FCU', 'START_SERVO', 'SET_GUIDED', 'ARM', 'TAKEOFF', 'CLIMB',
               'SQUARE', 'HOLD', 'LAND', 'RELEASE', 'DONE', 'PICKUP_GRIP', 'DROP',
               'FTM_ALIGN']


def yaw_from_quat(q):
    """Extract yaw (rad) from a geometry_msgs Quaternion."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Frame8FlightNode(Node):
    def __init__(self):
        super().__init__('frame8_flight_node')

        # Which trajectory? (parameter 'mission', default MISSION above)
        self.declare_parameter('mission', MISSION)
        self.mission = str(self.get_parameter('mission').value).strip().upper()
        if self.mission not in ('LINE', 'SQUARE', 'CIRCLE', 'PICKUP', 'DELIVERY'):
            raise ValueError(f"mission must be LINE, SQUARE, CIRCLE, PICKUP or DELIVERY, not '{self.mission}'")

        self.declare_parameter('use_ftm_landing', FTM_ALIGN_ENABLED)
        self.declare_parameter('ftm_pad_x', FTM_PAD_X)
        self.declare_parameter('ftm_pad_y', FTM_PAD_Y)
        self.declare_parameter('ftm_align_tolerance', FTM_ALIGN_TOL)
        self.use_ftm_landing = bool(self.get_parameter('use_ftm_landing').value)
        self.ftm_pad_x = float(self.get_parameter('ftm_pad_x').value)
        self.ftm_pad_y = float(self.get_parameter('ftm_pad_y').value)
        self.ftm_align_tolerance = float(self.get_parameter('ftm_align_tolerance').value)

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # Subscriptions for telemetry and diagnostics
        self.state_sub = self.create_subscription(
            State, '/mavros/state', self.state_cb, qos_profile)
        self.pose_sub = self.create_subscription(
            PoseStamped, '/mavros/local_position/pose', self.pose_cb, qos_profile)
        self.status_event_sub = self.create_subscription(
            StatusEvent, '/mavros/status_event', self.status_event_cb, qos_profile)
        self.statustext_sub = self.create_subscription(
            StatusText, '/mavros/statustext/recv', self.statustext_cb, qos_profile)
        self.vel_body_sub = self.create_subscription(
            TwistStamped, '/mavros/local_position/velocity_body', self.vel_body_cb, qos_profile)
        self.vel_local_sub = self.create_subscription(
            TwistStamped, '/mavros/local_position/velocity_local', self.vel_local_cb, qos_profile)

        # FTM landing-pad localization topics (published by ftm_serial_bridge.py).
        self.ftm_offset_sub = self.create_subscription(
            PointStamped, '/ftm/landing_offset', self.ftm_offset_cb, 10)
        self.ftm_valid_sub = self.create_subscription(
            Bool, '/ftm/landing_valid', self.ftm_valid_cb, 10)
        self.ftm_anchor_count_sub = self.create_subscription(
            UInt8, '/ftm/valid_anchor_count', self.ftm_anchor_count_cb, 10)
        self.ftm_ranges_sub = self.create_subscription(
            Float32MultiArray, '/ftm/anchor_ranges', self.ftm_ranges_cb, 10)

        # Publisher for raw position targets (body-relative control)
        self.setpoint_pub = self.create_publisher(
            PositionTarget, '/mavros/setpoint_raw/local', 10)

        self.set_mode_client = self.create_client(SetMode, '/mavros/set_mode')
        self.arming_client = self.create_client(CommandBool, '/mavros/cmd/arming')
        self.takeoff_client = self.create_client(CommandTOL, '/mavros/cmd/takeoff')
        self.servo_client = self.create_client(CommandLong, '/mavros/cmd/command')

        self.current_state = State()
        self.current_pose = PoseStamped()
        self.has_pose = False

        # Latest FTM position is expressed in the fixed anchor-map frame.
        self.ftm_x = float('nan')
        self.ftm_y = float('nan')
        self.ftm_received_at = None
        self.ftm_valid = False
        self.ftm_anchor_count = 0
        self.ftm_ranges = []
        self.ftm_leg_active = False
        self.ftm_stable_since = None
        self.ftm_alignment_failed = False
        self.ftm_alignment_complete = False

        self.z0 = 0.0
        self.last_target = [0.0, 0.0, 0.0]          # last body offset sent [fwd, left, up]
        self.dest = (float('nan'),) * 3             # where that offset should end up (EKF frame)
        self.leg_sent = False                       # has this leg's command been sent yet?
        self.servo_pwm = float('nan')               # last PWM sent to the payload servo
        self.servo_ack = None                       # None = no reply yet, True/False = FCU answer
        self.payload_sent = False                   # has the release command been sent?
        self.payload_tries = 0
        self.drop_sent = False
        self.drop_tries = 0
        self.drop_failed = False
        self.delivery_drop_pending = False
        self.delivery_return_started = False  # True only after ground release; final landing ends mission
        self.final_landing_complete = False   # terminal latch after the return-home landing
        # Initial package grip before takeoff (DELIVERY mission).
        self.start_servo_sent = False
        self.start_servo_tries = 0
        # PICKUP mission: the arm starts OPEN (ready to take the package) and closes at the pickup
        self.servo_at_arming = SERVO_RELEASE_PWM if self.mission == 'PICKUP' else SERVO_HOLD_PWM
        self.pickup_pending = False                 # the landing in progress is the pickup landing
        self.grip_sent = False
        self.grip_tries = 0
        self.home_xy = None                         # EKF x, y where the first takeoff started
        self.home_target = [0.0, 0.0, 0.0]          # body offset back to home, worked out when that leg starts
        self.cmd_v = (0.0, 0.0)                     # velocity command being streamed (forward, left)
        self.vel_body = (float('nan'),) * 3         # EKF velocity, body frame (forward/left/up)
        self.vel_local = (float('nan'),) * 3        # EKF velocity, local frame (east/north/up)

        # ---- Flight Logging Setup ----
        log_dir = os.path.expanduser('~/flight_logs')
        os.makedirs(log_dir, exist_ok=True)
        timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S') + f'_{self.mission}'

        # 1. Pose telemetry log (10 Hz)
        self.log_path = os.path.join(log_dir, f'pose_frame8_{timestamp_str}.csv')
        self.log_file = open(self.log_path, 'w', buffering=1)
        self.log_file.write(
            't_s,stage,mode,armed,x,y,z,z_rel,yaw_deg,'
            'cmd_fwd,cmd_left,cmd_up,dst_x,dst_y,dst_z,servo_pwm,'
            'cmd_vx,cmd_vy,vb_x,vb_y,vl_x,vl_y\n')

        # 2. MAVROS Status Event log
        self.event_log_path = os.path.join(log_dir, f'status_events_{timestamp_str}.csv')
        self.event_file = open(self.event_log_path, 'w', buffering=1)
        self.event_file.write('t_s,event_id,severity,name,text\n')

        # 3. MAVROS StatusText log
        self.text_log_path = os.path.join(log_dir, f'statustext_{timestamp_str}.csv')
        self.text_file = open(self.text_log_path, 'w', buffering=1)
        self.text_file.write('t_s,severity,text\n')

        self.start_time = self.get_clock().now()
        self.last_sync = self.start_time

        self.log_timer = self.create_timer(0.1, self.log_cb)

        # 4. Raw sensor readings: one table, RAW_LOG_HZ rows per second, same t_s clock as
        #    the pose log. A blank cell means no new message arrived for that sensor since
        #    the previous row, so dropouts show up as gaps.
        self.raw_log_path = os.path.join(log_dir, f'raw_sensor_reading_{timestamp_str}.csv')
        self.raw_file = open(self.raw_log_path, 'w', buffering=1)
        flow_cols = ['flow_x', 'flow_y', 'comp_x', 'comp_y', 'quality', 'gd_m', 'rate_x', 'rate_y']
        self.raw_groups = {
            'gd':   ['fgd_range_m'],                                  # /optical_flow/ground_distance
            'of':   ['of_' + c for c in flow_cols],                   # /optical_flow/raw/optical_flow
            'snd':  ['snd_' + c for c in flow_cols],                  # /optical_flow/raw/send
            'rf':   ['rf_range_m'],                                   # /rangefinder/rangefinder
            'mag':  ['mag_x_uT', 'mag_y_uT', 'mag_z_uT', 'mag_norm_uT'],  # /imu/mag
            'sp':   ['static_press_Pa'],                              # /imu/static_pressure
            'dp':   ['diff_press_Pa'],                                # /imu/diff_pressure
        }
        header = ['t_s', 'stage'] + [c for cols in self.raw_groups.values() for c in cols]
        self.raw_file.write(','.join(header) + '\n')
        self.raw_latest = {}      # newest value of every column
        self.raw_fresh = set()    # sensor groups that received a message since the last row

        self.raw_subs = [
            self.create_subscription(Range, '/mavros/optical_flow/ground_distance',
                                     self.raw_gd_cb, qos_profile),
            self.create_subscription(OpticalFlow, '/mavros/optical_flow/raw/optical_flow',
                                     lambda m: self.raw_flow_cb('of', m), qos_profile),
            self.create_subscription(OpticalFlow, '/mavros/optical_flow/raw/send',
                                     lambda m: self.raw_flow_cb('snd', m), qos_profile),
            self.create_subscription(Range, '/mavros/rangefinder/rangefinder',
                                     self.raw_rf_cb, qos_profile),
            self.create_subscription(MagneticField, '/mavros/imu/mag',
                                     self.raw_mag_cb, qos_profile),
            self.create_subscription(FluidPressure, '/mavros/imu/static_pressure',
                                     lambda m: self.raw_press_cb('sp', m), qos_profile),
            self.create_subscription(FluidPressure, '/mavros/imu/diff_pressure',
                                     lambda m: self.raw_press_cb('dp', m), qos_profile),
        ]
        self.raw_timer = self.create_timer(1.0 / RAW_LOG_HZ, self.raw_log_cb)
        self.get_logger().info(f'Logging raw sensor readings to {self.raw_log_path}')
        self.get_logger().info(f'Logging Frame 8 telemetry to {log_dir}/')

        self.stage = WAIT_FCU
        self.last_request = self.get_clock().now()

        # Legs. [Forward (m), Left (m), Up (m)] = one relative position step, sent ONCE and then
        # waited for. 'CIRCLE' = fly the circle with a streamed velocity (see run_circle). A
        # [0, 0, 0] leg holds position until the drone is still (first: settle after takeoff,
        # last: steady the drone, e.g. after the circle).
        L, S = LINE_LENGTH, SQUARE_SIDE
        missions = {
            'LINE':   [[0.0, 0.0, 0.0], [L, 0.0, 0.0], [0.0, 0.3, 0.0], [-L, 0.0, 0.0], [0.0, 0.3, 0.0], [L, 0.0, 0.0], [0.0, 0.3, 0.0], [-L, 0.0, 0.0], [0.0, 0.0, 0.0]],
            'SQUARE': [[0.0, 0.0, 0.0], [L, 0.0, 0.0], [0.0, 0.3, 0.0], [-L, 0.0, 0.0], [0.0, 0.3, 0.0], [L, 0.0, 0.0], [0.0, 0.3, 0.0], [-L, 0.0, 0.0], [0.0, 0.0, 0.0]],
            'CIRCLE': [[0.0, 0.0, 0.0], 'CIRCLE', [0.0, 0.0, 0.0]],
            # settle, forward, PICKUP = land + grip + take off again, settle, sideways, back home, settle
            'PICKUP': [[0.0, 0.0, 0.0], [L, 0.0, 0.0], 'PICKUP', [0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]],
            'DELIVERY': [[0.0, 0.0, 0.0], [DELIVERY_FORWARD, 0.0, 0.0],
                         [0.0, DELIVERY_LEFT, 0.0], 'DROP', 'HOME', [0.0, 0.0, 0.0]],
        }
        self.waypoints = missions[self.mission]
        self.get_logger().info(f'Trajectory: {self.mission}')
        self.get_logger().info(
            f'FTM landing alignment: {self.use_ftm_landing}; '
            f'pad centre=({self.ftm_pad_x:.2f}, {self.ftm_pad_y:.2f})')
        self.current_wp_idx = 0
        self.dwell_start = None
        self.dwell_pos = (0.0, 0.0, 0.0)

        self.timer = self.create_timer(0.05, self.timer_cb)
        self.get_logger().info('Waiting for FCU connection...')

    def state_cb(self, msg):
        self.current_state = msg

    def pose_cb(self, msg):
        self.current_pose = msg
        self.has_pose = True

    def ftm_offset_cb(self, msg):
        self.ftm_x = float(msg.point.x)
        self.ftm_y = float(msg.point.y)
        self.ftm_received_at = self.get_clock().now()

    def ftm_valid_cb(self, msg):
        self.ftm_valid = bool(msg.data)

    def ftm_anchor_count_cb(self, msg):
        self.ftm_anchor_count = int(msg.data)

    def ftm_ranges_cb(self, msg):
        self.ftm_ranges = list(msg.data)

    def ftm_is_fresh(self):
        if self.ftm_received_at is None or not self.ftm_valid:
            return False
        age = (self.get_clock().now() - self.ftm_received_at).nanoseconds / 1e9
        return (age <= FTM_DATA_MAX_AGE and
                self.ftm_anchor_count >= FTM_MIN_ANCHORS and
                math.isfinite(self.ftm_x) and math.isfinite(self.ftm_y))

    def start_ftm_alignment(self):
        self.ftm_leg_active = False
        self.ftm_stable_since = None
        self.ftm_alignment_failed = False
        self.ftm_alignment_complete = False
        self.stage = FTM_ALIGN
        self.mark_request()
        self.get_logger().info(
            f'FTM landing alignment started. Pad centre=({self.ftm_pad_x:.2f}, '
            f'{self.ftm_pad_y:.2f}) m in anchor frame.')

    def run_ftm_alignment(self):
        if self.ftm_alignment_failed:
            return

        # Never move based on stale, invalid, or under-constrained FTM data.
        if not self.ftm_is_fresh():
            self.ftm_stable_since = None
            self.get_logger().warn(
                'FTM landing data is not valid/fresh or fewer than 3 anchors are available. '
                'Holding position; no alignment command will be sent.',
                throttle_duration_sec=2.0)
            return

        # Wait for the previous one-shot body-relative correction to settle.
        if self.ftm_leg_active:
            p = self.current_pose.pose.position
            dist = math.sqrt((self.dest[0] - p.x) ** 2 +
                             (self.dest[1] - p.y) ** 2 +
                             (self.dest[2] - p.z) ** 2)
            if dist > WP_TOL:
                if self.elapsed() > FTM_CORRECTION_TIMEOUT:
                    self.get_logger().error(
                        'FTM correction did not settle before timeout. '
                        'Stopping automatic alignment and holding position.')
                    self.ftm_alignment_failed = True
                return
            self.ftm_leg_active = False
            self.mark_request()

        # FTM gives drone position in anchor frame. Convert pad-minus-drone error
        # into the existing body-relative [forward, left] convention.
        dx = self.ftm_pad_x - self.ftm_x
        dy = self.ftm_pad_y - self.ftm_y
        error = math.hypot(dx, dy)

        if error <= self.ftm_align_tolerance:
            if self.ftm_stable_since is None:
                self.ftm_stable_since = self.get_clock().now()
            stable_s = (self.get_clock().now() - self.ftm_stable_since).nanoseconds / 1e9
            if stable_s >= FTM_STABLE_TIME:
                self.get_logger().info(
                    f'FTM alignment confirmed: pad error={error:.2f} m. '
                    'Proceeding to the existing landing hold.')
                self.ftm_alignment_complete = True
                self.stage = HOLD
                self.mark_request()
            return

        self.ftm_stable_since = None
        yaw = yaw_from_quat(self.current_pose.pose.orientation)
        body_forward = dx * math.cos(yaw) + dy * math.sin(yaw)
        body_left = -dx * math.sin(yaw) + dy * math.cos(yaw)
        scale = min(1.0, FTM_MAX_CORRECTION / max(error, 1e-6))
        correction = [body_forward * scale, body_left * scale, 0.0]

        self.begin_leg(correction)
        self.ftm_leg_active = True
        self.get_logger().info(
            f'FTM correction sent: forward={correction[0]:.2f} m, '
            f'left={correction[1]:.2f} m; remaining pad error={error:.2f} m.')

    def status_event_cb(self, msg):
        if self.event_file is not None:
            t = (self.get_clock().now() - self.start_time).nanoseconds / 1e9
            ev_id = getattr(msg, 'event_id', 0)
            severity = getattr(msg, 'severity', 0)
            name = getattr(msg, 'name', '')
            text = getattr(msg, 'text', '').replace(',', ' ')
            self.event_file.write(f'{t:.2f},{ev_id},{severity},{name},{text}\n')

    def statustext_cb(self, msg):
        if self.text_file is not None:
            t = (self.get_clock().now() - self.start_time).nanoseconds / 1e9
            severity = getattr(msg, 'severity', 0)
            text = getattr(msg, 'text', '').replace(',', ' ')
            self.text_file.write(f'{t:.2f},{severity},{text}\n')

    def vel_body_cb(self, msg):
        v = msg.twist.linear
        self.vel_body = (v.x, v.y, v.z)

    def vel_local_cb(self, msg):
        v = msg.twist.linear
        self.vel_local = (v.x, v.y, v.z)

    # ---- raw sensor reading callbacks: just remember the newest values ----
    def raw_gd_cb(self, msg):
        self.raw_latest['fgd_range_m'] = msg.range
        self.raw_fresh.add('gd')

    def raw_flow_cb(self, prefix, msg):
        self.raw_latest.update({
            f'{prefix}_flow_x': msg.flow.x, f'{prefix}_flow_y': msg.flow.y,
            f'{prefix}_comp_x': msg.flow_comp_m.x, f'{prefix}_comp_y': msg.flow_comp_m.y,
            f'{prefix}_quality': msg.quality, f'{prefix}_gd_m': msg.ground_distance,
            f'{prefix}_rate_x': msg.flow_rate.x, f'{prefix}_rate_y': msg.flow_rate.y,
        })
        self.raw_fresh.add(prefix)

    def raw_rf_cb(self, msg):
        self.raw_latest['rf_range_m'] = msg.range
        self.raw_fresh.add('rf')

    def raw_mag_cb(self, msg):
        # MAVROS multiplies the FCU's milligauss reading by 1000 and labels it Tesla, so the
        # published number is milligauss * 1000. milligauss * 0.1 = microtesla, hence * 1e-4.
        # (Checked against your logs: this gives ~45 uT on the ground, Earth's normal field.)
        x = msg.magnetic_field.x * 1e-4
        y = msg.magnetic_field.y * 1e-4
        z = msg.magnetic_field.z * 1e-4
        self.raw_latest.update({'mag_x_uT': x, 'mag_y_uT': y, 'mag_z_uT': z,
                                'mag_norm_uT': math.sqrt(x * x + y * y + z * z)})
        self.raw_fresh.add('mag')

    def raw_press_cb(self, group, msg):
        col = 'static_press_Pa' if group == 'sp' else 'diff_press_Pa'
        self.raw_latest[col] = msg.fluid_pressure
        self.raw_fresh.add(group)

    def raw_log_cb(self):
        if self.raw_file is None:
            return
        t = (self.get_clock().now() - self.start_time).nanoseconds / 1e9
        row = [f'{t:.2f}', STAGE_NAMES[self.stage]]
        for group, cols in self.raw_groups.items():
            for col in cols:
                v = self.raw_latest.get(col)
                row.append(f'{v:.8g}' if (group in self.raw_fresh and v is not None) else '')
        self.raw_fresh.clear()
        self.raw_file.write(','.join(row) + '\n')

    def set_servo(self, pwm, why):
        """Ask the flight controller to put servo output SERVO_NUM at `pwm` microseconds.

        Uses MAV_CMD_DO_SET_SERVO (183): param1 = output number, param2 = PWM. Returns False
        if the MAVROS service is not available yet, so the caller can try again.
        """
        if not self.servo_client.service_is_ready():
            return False
        req = CommandLong.Request()
        req.broadcast = False
        req.command = 183                 # MAV_CMD_DO_SET_SERVO
        req.confirmation = 0
        req.param1 = float(SERVO_NUM)
        req.param2 = float(pwm)
        self.servo_ack = None
        self.servo_pwm = float(pwm)
        self.servo_client.call_async(req).add_done_callback(self.servo_done_cb)
        self.get_logger().info(f'Servo {SERVO_NUM} -> {pwm} us ({why}).')
        return True

    def servo_done_cb(self, future):
        try:
            res = future.result()
            self.servo_ack = bool(res.success)
            self.get_logger().info(
                f'Servo command result: success={res.success}, result={res.result}')
        except Exception as e:
            self.servo_ack = False
            self.get_logger().error(f'Servo command failed: {e}')

    def elapsed(self):
        return (self.get_clock().now() - self.last_request).nanoseconds / 1e9

    def mark_request(self):
        self.last_request = self.get_clock().now()

    def expire_timer(self):
        self.last_request = Time(seconds=0, clock_type=self.get_clock().clock_type)

    def log_cb(self):
        if not self.has_pose or self.log_file is None:
            return
        now = self.get_clock().now()
        t = (now - self.start_time).nanoseconds / 1e9
        p = self.current_pose.pose.position
        yaw = math.degrees(yaw_from_quat(self.current_pose.pose.orientation))
        c = self.last_target
        d = self.dest

        self.log_file.write(
            f'{t:.2f},{STAGE_NAMES[self.stage]},{self.current_state.mode},'
            f'{int(self.current_state.armed)},{p.x:.3f},{p.y:.3f},{p.z:.3f},'
            f'{p.z - self.z0:.3f},{yaw:.1f},{c[0]:.3f},{c[1]:.3f},{c[2]:.3f},'
            f'{d[0]:.3f},{d[1]:.3f},{d[2]:.3f},{self.servo_pwm:.0f},'
            f'{self.cmd_v[0]:.3f},{self.cmd_v[1]:.3f},'
            f'{self.vel_body[0]:.3f},{self.vel_body[1]:.3f},'
            f'{self.vel_local[0]:.3f},{self.vel_local[1]:.3f}\n')

        if (now - self.last_sync).nanoseconds > 1e9:
            self.log_file.flush()
            if self.event_file:
                self.event_file.flush()
            if self.text_file:
                self.text_file.flush()
            if self.raw_file:
                self.raw_file.flush()
                os.fsync(self.raw_file.fileno())
            os.fsync(self.log_file.fileno())
            self.last_sync = now

    def close_logs(self):
        for f in [self.log_file, self.event_file, self.text_file, self.raw_file]:
            if f is not None:
                f.flush()
                os.fsync(f.fileno())
                f.close()
        self.log_file = None
        self.event_file = None
        self.text_file = None
        self.raw_file = None

    def next_leg(self):
        """Finish the current leg and move on (to HOLD if it was the last one)."""
        self.dwell_start = None
        self.cmd_v = (0.0, 0.0)
        self.current_wp_idx += 1
        self.leg_sent = False
        self.mark_request()
        if self.current_wp_idx >= len(self.waypoints):
            self.get_logger().info(
                f'Mission complete! Holding for {HOLD_TIME} s, then landing.')
            self.stage = HOLD

    def run_circle(self):
        """Stream a body-frame velocity whose direction turns at a steady rate.

        Velocity = v * (cos a, sin a) with a = w * t. Integrating gives x = r sin(w t),
        y = r (1 - cos(w t)): a circle of radius r = v / w that starts at the drone,
        first moves forward, curves toward the left, and is back at the start after 2*pi/w.
        The heading is held (yaw rate 0), so the nose keeps pointing the same way.
        """
        omega = CIRCLE_SPEED / CIRCLE_RADIUS                      # rad/s
        t_circle = CIRCLE_TURNS * 2.0 * math.pi / omega           # s
        if not self.leg_sent:
            self.leg_sent = True
            self.mark_request()                                    # elapsed() = time since the circle began
            side = 'left' if CIRCLE_DIRECTION > 0 else 'right'
            self.get_logger().info(
                f'Circle: radius {CIRCLE_RADIUS} m, speed {CIRCLE_SPEED} m/s, curving {side}, '
                f'{CIRCLE_TURNS} turn(s), {t_circle:.1f} s.')
        t = self.elapsed()
        if t < t_circle:
            a = CIRCLE_DIRECTION * omega * t
            self.publish_velocity((CIRCLE_SPEED * math.cos(a), CIRCLE_SPEED * math.sin(a), 0.0))
        elif t < t_circle + CIRCLE_BRAKE_TIME:
            self.publish_velocity((0.0, 0.0, 0.0))                 # brake before the settle leg
        else:
            self.get_logger().info('Circle finished.')
            self.next_leg()

    def start_pickup(self):
        """Hold at the pickup position, then land (see the HOLD stage)."""
        self.get_logger().info(f'Pickup: holding {PICKUP_HOLD_TIME} s before landing.')
        self.pickup_pending = True
        self.mark_request()      # start the hold timer (expire_timer() here ended the hold after one tick)
        self.stage = HOLD

    def home_offset(self):
        """Body-frame [forward, left, up] offset from here back to where the first takeoff started."""
        if self.home_xy is None:
            return [0.0, 0.0, 0.0]
        p = self.current_pose.pose.position
        yaw = yaw_from_quat(self.current_pose.pose.orientation)
        dx, dy = self.home_xy[0] - p.x, self.home_xy[1] - p.y
        c, s = math.cos(yaw), math.sin(yaw)
        return [dx * c + dy * s, -dx * s + dy * c, 0.0]

    def begin_leg(self, target):
        """Send one relative command and work out where it should end up.

        ArduPilot adds a body-frame offset to the CURRENT position every time a message
        arrives, so it must be sent once, never streamed.
        """
        p = self.current_pose.pose.position
        yaw = yaw_from_quat(self.current_pose.pose.orientation)   # heading, ENU (0 = East)
        c, s = math.cos(yaw), math.sin(yaw)
        # forward = (cos, sin), left = (-sin, cos) in the EKF's x/y frame
        self.dest = (p.x + target[0] * c - target[1] * s,
                     p.y + target[0] * s + target[1] * c,
                     p.z + target[2])
        self.dwell_start = None
        self.publish_setpoint(target)
        self.leg_sent = True
        self.mark_request()
        self.get_logger().info(
            f'Leg {self.current_wp_idx}: offset {target} sent once, '
            f'destination x={self.dest[0]:.2f} y={self.dest[1]:.2f} z={self.dest[2]:.2f}')

    def timer_cb(self):
        if self.final_landing_complete and self.stage != DONE:
            return
        if not self.has_pose or not self.current_state.connected:
            return

        if self.stage == WAIT_FCU:
            self.get_logger().info('FCU connected.')
            if self.mission == 'DELIVERY':
                self.stage = START_SERVO
                self.start_servo_sent = False
                self.mark_request()
            else:
                self.set_servo(self.servo_at_arming, 'servo start position')
                self.stage = SET_GUIDED

        elif self.stage == START_SERVO:
            # Close the gripper before arming/takeoff. A MAVLink ACK confirms command
            # acceptance, not physical jaw position; the settle delay allows movement.
            if not self.start_servo_sent:
                if self.set_servo(SERVO_HOLD_PWM, 'close and secure package before takeoff'):
                    self.start_servo_sent = True
                    self.start_servo_tries += 1
                    self.mark_request()
            elif self.servo_ack is False and self.start_servo_tries < PAYLOAD_TRIES and self.elapsed() > 1.0:
                self.get_logger().warn('Initial close command was rejected; retrying.')
                if self.set_servo(SERVO_HOLD_PWM, 'retry initial package grip'):
                    self.start_servo_tries += 1
                    self.mark_request()
            elif self.servo_ack is True and self.elapsed() >= SERVO_START_SETTLE:
                self.get_logger().info('Initial servo-close command accepted; proceeding to GUIDED.')
                self.servo_at_arming = SERVO_HOLD_PWM
                self.stage = SET_GUIDED
                self.mark_request()
            elif self.servo_ack is False and self.start_servo_tries >= PAYLOAD_TRIES and self.elapsed() > 1.0:
                self.get_logger().error('Could not get FCU acceptance for initial servo close. Aborting before takeoff.')
                self.stage = DONE

        elif self.stage == SET_GUIDED:
            if self.current_state.mode == 'GUIDED':
                self.get_logger().info('In GUIDED mode.')
                self.stage = ARM
            elif self.elapsed() > 2.0 and self.set_mode_client.service_is_ready():
                req = SetMode.Request()
                req.custom_mode = 'GUIDED'
                self.set_mode_client.call_async(req)
                self.get_logger().info('Requesting GUIDED...')
                self.mark_request()

        elif self.stage == ARM:
            if self.current_state.armed:
                self.z0 = self.current_pose.pose.position.z
                self.get_logger().info(f'Armed. z0={self.z0:.2f} m')
                if self.home_xy is None:                      # first takeoff = home
                    p0 = self.current_pose.pose.position
                    self.home_xy = (p0.x, p0.y)
                    self.get_logger().info(f'Home recorded at x={p0.x:.2f} y={p0.y:.2f}')
                self.set_servo(self.servo_at_arming, 'servo start position')
                self.stage = TAKEOFF
                self.expire_timer()
            elif self.elapsed() > 2.0 and self.arming_client.service_is_ready():
                req = CommandBool.Request()
                req.value = True
                self.arming_client.call_async(req)
                self.get_logger().info('Requesting arm...')
                self.mark_request()

        elif self.stage == TAKEOFF:
            if self.current_state.armed is False:
                self.get_logger().warn('Disarmed before takeoff. Re-arming.')
                self.stage = ARM
                return
            if self.current_pose.pose.position.z - self.z0 > 0.3:
                self.stage = CLIMB
            elif self.elapsed() > 3.0 and self.takeoff_client.service_is_ready():
                req = CommandTOL.Request()
                req.altitude = float(TAKEOFF_ALT)
                self.takeoff_client.call_async(req)
                self.get_logger().info(f'Takeoff command sent ({TAKEOFF_ALT} m).')
                self.mark_request()

        elif self.stage == CLIMB:
            # The first body command overrides the takeoff, so wait until it is nearly up.
            if self.current_pose.pose.position.z - self.z0 >= TAKEOFF_ALT * 0.9:
                self.get_logger().info('Reached takeoff altitude. Starting Frame 8 mission.')
                self.stage = SQUARE
                self.leg_sent = False
                self.mark_request()

        elif self.stage == SQUARE:
            target = self.waypoints[self.current_wp_idx]
            if target == 'CIRCLE':
                self.run_circle()
                return
            if target == 'PICKUP':
                self.start_pickup()
                return
            if target == 'DROP':
                # Delivery point reached: hold, land, and only then release the package.
                self.delivery_drop_pending = True
                self.drop_sent = False
                self.drop_tries = 0
                self.drop_failed = False
                self.get_logger().info(
                    'Reached delivery point. Holding briefly, then landing before package release.')
                self.stage = HOLD
                self.mark_request()
                return
            if target == 'HOME':
                if not self.leg_sent:
                    self.home_target = self.home_offset()
                target = self.home_target
            if not self.leg_sent:
                self.begin_leg(target)

            p = self.current_pose.pose.position
            dist_xy = math.hypot(self.dest[0] - p.x, self.dest[1] - p.y)
            dist_z = abs(self.dest[2] - p.z)
            now = self.get_clock().now()

            if dist_xy < WP_TOL and dist_z < WP_TOL:
                moved = math.sqrt((p.x - self.dwell_pos[0])**2 +
                                  (p.y - self.dwell_pos[1])**2 +
                                  (p.z - self.dwell_pos[2])**2)
                if self.dwell_start is None or moved > WP_STILL:
                    self.dwell_start = now
                    self.dwell_pos = (p.x, p.y, p.z)
                settled = (now - self.dwell_start).nanoseconds / 1e9 >= WP_DWELL
            else:
                self.dwell_start = None
                settled = False

            timed_out = self.elapsed() > WP_TIMEOUT

            if settled or timed_out:
                if timed_out and not settled:
                    self.get_logger().warn(
                        f'Leg {self.current_wp_idx} timeout '
                        f'(still {dist_xy:.2f} m from destination), moving on.')
                self.get_logger().info(f'Completed leg {self.current_wp_idx}: offset {target}')
                self.dwell_start = None
                self.current_wp_idx += 1
                self.leg_sent = False
                self.mark_request()

                if self.current_wp_idx >= len(self.waypoints):
                    self.get_logger().info(
                        f'Mission complete! Holding for {HOLD_TIME} s, then landing.')
                    self.stage = HOLD

        elif self.stage == HOLD:
            # Nothing is streamed: GUIDED keeps holding the last position target.
            hold_time = PICKUP_HOLD_TIME if self.pickup_pending else HOLD_TIME
            if self.elapsed() >= hold_time:
                final_landing = not self.delivery_drop_pending and (
                    self.mission != 'DELIVERY' or self.delivery_return_started)
                if self.use_ftm_landing and final_landing and not self.ftm_alignment_complete:
                    self.get_logger().info(
                        'Pre-landing hold complete. Starting FTM pad alignment.')
                    self.start_ftm_alignment()
                else:
                    self.get_logger().info('Hold finished. Switching to LAND mode.')
                    self.expire_timer()
                    self.stage = LAND

        elif self.stage == FTM_ALIGN:
            self.run_ftm_alignment()

        elif self.stage == LAND:
            if self.current_state.mode == 'LAND':
                self.get_logger().info('LAND mode active. Descending...',
                                       throttle_duration_sec=2.0)
                if not self.current_state.armed:
                    self.get_logger().info('Landed and disarmed successfully.')
                    if self.delivery_drop_pending:
                        self.get_logger().info(
                            'Landed at delivery point. Releasing package while disarmed.')
                        self.stage = DROP
                    elif self.mission == 'DELIVERY' and self.delivery_return_started:
                        # This is the SECOND landing: home has been reached. Do not enter
                        # RELEASE or any path that can request GUIDED/ARM/TAKEOFF again.
                        self.get_logger().info(
                            'Returned home and landed. Delivery mission is finished.')
                        self.final_landing_complete = True
                        self.stage = DONE
                    elif self.pickup_pending:
                        self.pickup_pending = False
                        self.grip_sent = False
                        self.grip_tries = 0
                        self.stage = PICKUP_GRIP
                    else:
                        self.payload_sent = False
                        self.payload_tries = 0
                        self.stage = RELEASE
            elif self.elapsed() > 1.0 and self.set_mode_client.service_is_ready():
                req = SetMode.Request()
                req.custom_mode = 'LAND'
                self.set_mode_client.call_async(req)
                self.get_logger().info('Requesting LAND mode...')
                self.mark_request()

        elif self.stage == DROP:
            # The delivery landing has completed. Open the gripper while disarmed.
            if not self.drop_sent:
                height = self.raw_latest.get('rf_range_m')
                if height is not None and height > RELEASE_MAX_HEIGHT:
                    self.get_logger().error(
                        f'At delivery stage but rangefinder reads {height:.2f} m. '
                        'Refusing to release package away from the ground.')
                    self.drop_failed = True
                    self.delivery_drop_pending = False
                    self.final_landing_complete = True
                    self.stage = DONE
                elif self.set_servo(SERVO_RELEASE_PWM, 'release package after delivery landing'):
                    self.drop_sent = True
                    self.drop_tries = 1
                    self.mark_request()
            elif (self.servo_ack is False and self.drop_tries < PAYLOAD_TRIES
                  and self.elapsed() > 1.0):
                self.get_logger().warn('Ground release command was not accepted; retrying.')
                if self.set_servo(SERVO_RELEASE_PWM, 'retry ground package release'):
                    self.drop_tries += 1
                    self.mark_request()
            elif self.elapsed() >= PAYLOAD_TIME:
                if self.servo_ack is True:
                    self.get_logger().info(
                        'Package release accepted on the ground. Preparing to take off again.')
                    self.delivery_drop_pending = False
                    self.delivery_return_started = True
                    self.servo_at_arming = SERVO_HOLD_PWM
                    self.current_wp_idx += 1  # next waypoint is HOME
                    self.leg_sent = False
                    self.mark_request()
                    self.stage = SET_GUIDED  # GUIDED, arm, take off, then fly HOME
                else:
                    self.get_logger().error(
                        'Package release was not accepted after retries. Staying landed; '
                        'will not take off without a confirmed release.')
                    self.drop_failed = True
                    self.delivery_drop_pending = False
                    self.final_landing_complete = True
                    self.stage = DONE

        elif self.stage == RELEASE:
            # DELIVERY already released the package at the waypoint; do not reopen at home.
            if self.mission == 'DELIVERY' and not self.drop_failed:
                self.get_logger().info('Delivery completed; package was released at the destination.')
                self.stage = DONE
                return
            # Landed and disarmed: open the arm to let the payload go, then finish.
            if self.mission == 'DELIVERY' and self.drop_failed:
                self.get_logger().warn('Package release failed in flight; leaving servo command unchanged after landing.')
                self.stage = DONE
                return
            if not self.payload_sent:
                height = self.raw_latest.get('rf_range_m')   # rangefinder, m (None = no reading yet)
                if height is not None and height > RELEASE_MAX_HEIGHT:
                    self.get_logger().warn(
                        f'Disarmed but the rangefinder reads {height:.2f} m, so the drone is not '
                        f'on the ground. Payload NOT released.')
                    self.stage = DONE
                elif self.set_servo(SERVO_RELEASE_PWM, 'release payload on the ground'):
                    self.payload_sent = True
                    self.payload_tries = 1
                    self.mark_request()
            elif (self.servo_ack is False and self.payload_tries < PAYLOAD_TRIES
                  and self.elapsed() > 1.0):
                self.get_logger().warn('Release command was not accepted, sending it again.')
                if self.set_servo(SERVO_RELEASE_PWM, 'release payload (retry)'):
                    self.payload_tries += 1
                    self.mark_request()
            elif self.elapsed() >= PAYLOAD_TIME:
                if self.servo_ack is True:
                    self.get_logger().info('Payload released.')
                else:
                    self.get_logger().warn('Release was NOT confirmed by the flight controller.')
                self.stage = DONE

        elif self.stage == PICKUP_GRIP:
            # Landed at the package: close the arm on it, give it time, then take off again.
            if not self.grip_sent:
                height = self.raw_latest.get('rf_range_m')   # rangefinder, m (None = no reading yet)
                if height is not None and height > RELEASE_MAX_HEIGHT:
                    self.get_logger().warn(
                        f'Disarmed but the rangefinder reads {height:.2f} m, so the drone is not '
                        f'on the ground. Pickup aborted.')
                    self.stage = DONE
                elif self.set_servo(SERVO_HOLD_PWM, 'grip package'):
                    self.grip_sent = True
                    self.grip_tries = 1
                    self.mark_request()
            elif (self.servo_ack is False and self.grip_tries < PAYLOAD_TRIES
                  and self.elapsed() > 1.0):
                self.get_logger().warn('Grip command was not accepted, sending it again.')
                if self.set_servo(SERVO_HOLD_PWM, 'grip package (retry)'):
                    self.grip_tries += 1
                    self.mark_request()
            elif self.elapsed() >= PICKUP_GRIP_TIME:
                if self.servo_ack is True:
                    self.get_logger().info('Package gripped. Taking off again.')
                    self.servo_at_arming = SERVO_HOLD_PWM      # keep it closed from now on
                    self.current_wp_idx += 1                   # carry on with the leg after PICKUP
                    self.leg_sent = False
                    self.mark_request()
                    self.stage = SET_GUIDED                    # GUIDED, arm, take off, climb
                else:
                    self.get_logger().warn(
                        'Grip was NOT confirmed by the flight controller. Staying on the ground.')
                    self.stage = DONE

        elif self.stage == DONE:
            self.final_landing_complete = True
            self.timer.cancel()
            self.get_logger().info(
                'Mission complete. Terminal state latched; no further arming or takeoff.')
            rclpy.shutdown()

    def publish_velocity(self, v):
        """Send a body-frame velocity [forward, left, up] in m/s.

        Unlike the relative position steps this IS meant to be streamed: ArduPilot takes each
        message as the new velocity target, and stops the drone if none arrives for GUID_TIMEOUT.
        """
        sp = PositionTarget()
        sp.header.stamp = self.get_clock().now().to_msg()
        sp.header.frame_id = 'map'
        sp.coordinate_frame = PositionTarget.FRAME_BODY_NED
        # velocity + yaw RATE only (type_mask 1479); position, acceleration and absolute yaw ignored
        sp.type_mask = (PositionTarget.IGNORE_PX | PositionTarget.IGNORE_PY |
                        PositionTarget.IGNORE_PZ | PositionTarget.IGNORE_AFX |
                        PositionTarget.IGNORE_AFY | PositionTarget.IGNORE_AFZ |
                        PositionTarget.IGNORE_YAW)
        sp.velocity.x = float(v[0])   # forward
        sp.velocity.y = float(v[1])   # left
        sp.velocity.z = float(v[2])   # up
        sp.yaw_rate = 0.0             # hold the heading
        self.cmd_v = (float(v[0]), float(v[1]))
        self.setpoint_pub.publish(sp)

    def publish_setpoint(self, target):
        sp = PositionTarget()
        sp.header.stamp = self.get_clock().now().to_msg()
        sp.header.frame_id = 'map'

        # Frame 8 (FRAME_BODY_NED). Type mask 2552 = use position + yaw, ignore the rest.
        sp.coordinate_frame = PositionTarget.FRAME_BODY_NED
        sp.type_mask = 2552

        # MAVROS expects body frames as forward / left / up and converts for the FCU.
        sp.position.x = target[0]  # Forward / Backward
        sp.position.y = target[1]  # Left / Right
        sp.position.z = target[2]  # Up / Down

        # In body frames ArduPilot treats yaw as an OFFSET from the current heading,
        # so 0.0 means "keep the heading". (An absolute angle here would spin the drone.)
        sp.yaw = 0.0
        self.last_target = [target[0], target[1], target[2]]

        self.setpoint_pub.publish(sp)


def main(args=None):
    rclpy.init(args=args)
    node = Frame8FlightNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close_logs()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()