#!/usr/bin/env python3
"""Read the ESP32 FTM initiator's $FTM serial stream and publish ROS 2 topics.

Expected line (for NUM_RESP=3):
$FTM,<esp_millis>,<range1_m>,<range2_m>,<range3_m>,<posA_m>,<posB_m>

The ESP32 sketch prints ranges and position in metres. A position is considered
usable only when at least three ranges are finite and both position coordinates
are finite. This is a geometry/availability check, not an accuracy guarantee.
"""
import math
import serial
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import Range
from std_msgs.msg import Bool, UInt8, Float32MultiArray, String


class FTMSerialBridge(Node):
    def __init__(self):
        super().__init__('ftm_serial_bridge')

        self.declare_parameter('serial_port', '/dev/ttyUSB0')
        self.declare_parameter('baud_rate', 115200)
        self.declare_parameter('num_anchors', 3)
        self.declare_parameter('minimum_valid_anchors', 3)

        self.port_name = str(self.get_parameter('serial_port').value)
        self.baud_rate = int(self.get_parameter('baud_rate').value)
        self.num_anchors = int(self.get_parameter('num_anchors').value)
        self.minimum_valid_anchors = int(
            self.get_parameter('minimum_valid_anchors').value)

        if self.num_anchors < 2 or self.num_anchors > 4:
            raise ValueError('num_anchors must be between 2 and 4')
        if not 2 <= self.minimum_valid_anchors <= self.num_anchors:
            raise ValueError('minimum_valid_anchors must be between 2 and num_anchors')

        self.serial_conn = None
        self.rx_buffer = bytearray()
        self.last_line_time = None
        self.latest_altitude_m = None
        self.latest_altitude_walltime = None
        self.last_altitude_tx = 0.0
        self.altitude_max_age_s = 0.5

        self.altitude_sub = self.create_subscription(
            Range, '/mavros/rangefinder/rangefinder', self.altitude_cb, 10)

        self.offset_pub = self.create_publisher(
            PointStamped, '/ftm/landing_offset', 10)
        self.valid_pub = self.create_publisher(
            Bool, '/ftm/landing_valid', 10)
        self.anchor_count_pub = self.create_publisher(
            UInt8, '/ftm/valid_anchor_count', 10)
        self.ranges_pub = self.create_publisher(
            Float32MultiArray, '/ftm/anchor_ranges', 10)
        self.status_pub = self.create_publisher(
            String, '/ftm/landing_status', 10)

        self.timer = self.create_timer(0.02, self.read_serial)
        self.get_logger().info(
            f'FTM bridge configured for {self.port_name} at {self.baud_rate} baud; '
            f'{self.num_anchors} responders, minimum {self.minimum_valid_anchors} valid.')

    def altitude_cb(self, msg):
        value = float(msg.range)
        if (math.isfinite(value) and value > 0.0 and
                value >= float(msg.min_range) and value <= float(msg.max_range)):
            self.latest_altitude_m = value
            self.latest_altitude_walltime = time.monotonic()

    def send_live_altitude(self):
        # The ESP32 sketch uses `alt <m>` to remove vertical separation from
        # slant ranges. Feed it the downward rangefinder continuously.
        if self.serial_conn is None or not self.serial_conn.is_open:
            return False
        if self.latest_altitude_m is None or self.latest_altitude_walltime is None:
            return False
        age = time.monotonic() - self.latest_altitude_walltime
        if age > self.altitude_max_age_s:
            return False
        now = time.monotonic()
        if now - self.last_altitude_tx < 0.2:
            return True
        try:
            self.serial_conn.write(f'alt {self.latest_altitude_m:.3f}\\n'.encode('ascii'))
            self.last_altitude_tx = now
            return True
        except (serial.SerialException, OSError) as exc:
            self.get_logger().error(f'Could not send live altitude to ESP32: {exc}')
            return False

    def connect_serial(self):
        if self.serial_conn is not None and self.serial_conn.is_open:
            return True
        try:
            self.serial_conn = serial.Serial(
                self.port_name, self.baud_rate, timeout=0.02)
            self.get_logger().info(f'Connected to FTM initiator on {self.port_name}')
            return True
        except (serial.SerialException, OSError) as exc:
            self.serial_conn = None
            self.publish_invalid(f'Waiting for serial device: {exc}')
            return False

    def publish_invalid(self, reason):
        self.valid_pub.publish(Bool(data=False))
        self.anchor_count_pub.publish(UInt8(data=0))
        self.status_pub.publish(String(data=reason))

    def parse_ftm_line(self, line):
        fields = line.strip().split(',')
        expected = 1 + 1 + self.num_anchors + 2
        if not fields or fields[0] != '$FTM' or len(fields) != expected:
            return None

        try:
            # ESP32 millis is retained for diagnostics; ROS receipt time is used
            # for freshness on the flight computer.
            esp_ms = int(fields[1])
            ranges = [float(v) for v in fields[2:2 + self.num_anchors]]
            pos_x = float(fields[-2])
            pos_y = float(fields[-1])
        except (ValueError, OverflowError):
            return None

        valid_ranges = [v for v in ranges if math.isfinite(v) and v > 0.0]
        position_valid = (
            len(valid_ranges) >= self.minimum_valid_anchors and
            math.isfinite(pos_x) and math.isfinite(pos_y)
        )
        return esp_ms, ranges, pos_x, pos_y, len(valid_ranges), position_valid

    def read_serial(self):
        if not self.connect_serial():
            return
        try:
            waiting = self.serial_conn.in_waiting
            if waiting > 0:
                self.rx_buffer.extend(self.serial_conn.read(waiting))
        except (serial.SerialException, OSError) as exc:
            self.publish_invalid(f'FTM serial read error: {exc}')
            try:
                self.serial_conn.close()
            except Exception:
                pass
            self.serial_conn = None
            self.rx_buffer.clear()
            return

        if b'\\n' not in self.rx_buffer:
            return
        raw_line, _, remainder = self.rx_buffer.partition(b'\\n')
        self.rx_buffer = bytearray(remainder)
        line = raw_line.decode('utf-8', errors='ignore').strip()
        if not line:
            return
        if not line.startswith('$FTM,'):
            # Ignore boot messages, altitude acknowledgements and heap diagnostics.
            return

        parsed = self.parse_ftm_line(line)
        if parsed is None:
            self.publish_invalid('Malformed FTM line')
            return

        esp_ms, ranges, pos_x, pos_y, count, valid = parsed
        altitude_fresh = (
            self.latest_altitude_walltime is not None and
            time.monotonic() - self.latest_altitude_walltime <= self.altitude_max_age_s)
        self.send_live_altitude()
        valid = valid and altitude_fresh
        self.anchor_count_pub.publish(UInt8(data=count))
        range_msg = Float32MultiArray()
        range_msg.data = [float(v) for v in ranges]
        self.ranges_pub.publish(range_msg)

        if valid:
            msg = PointStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'ftm_anchor_map'
            msg.point.x = pos_x
            msg.point.y = pos_y
            msg.point.z = 0.0
            self.offset_pub.publish(msg)
            self.valid_pub.publish(Bool(data=True))
            self.status_pub.publish(String(
                data=f'valid; anchors={count}; altitude={self.latest_altitude_m:.2f}m; '
                     f'esp_ms={esp_ms}; x={pos_x:.3f}; y={pos_y:.3f}'))
        else:
            self.valid_pub.publish(Bool(data=False))
            reason = 'rangefinder altitude missing/stale' if not altitude_fresh else 'insufficient anchors or invalid XY'
            self.status_pub.publish(String(
                data=f'invalid: {reason}; anchors={count}; position=({pos_x},{pos_y})'))

    def destroy_node(self):
        if self.serial_conn is not None:
            try:
                self.serial_conn.close()
            except Exception:
                pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = FTMSerialBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
