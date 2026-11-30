#!/usr/bin/env python3

import asyncio
import math
import threading
import time
from collections import deque

import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy
)

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import LaserScan

from tf2_ros import Buffer, TransformListener, TransformException

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import uvicorn


# ============================================================
# ROS 2 TELEMETRY NODE
# ============================================================

class Telemetry(Node):

    def __init__(self):

        super().__init__("quadcopter_web_dashboard")

        self.declare_parameter(
            "pose_topic",
            "/mavros/local_position/pose"
        )

        self.declare_parameter(
            "scan_topic",
            "/scan"
        )

        self.declare_parameter(
            "map_frame",
            "map"
        )

        self.declare_parameter(
            "history_points",
            1200
        )

        self.declare_parameter(
            "max_scan_points",
            1800
        )

        self.pose_topic = self.get_parameter(
            "pose_topic"
        ).value

        self.scan_topic = self.get_parameter(
            "scan_topic"
        ).value

        self.map_frame = self.get_parameter(
            "map_frame"
        ).value

        self.max_scan = int(
            self.get_parameter("max_scan_points").value
        )

        n = int(
            self.get_parameter("history_points").value
        )

        self.lock = threading.Lock()

        self.started = time.monotonic()

        # Position history
        self.t = deque(maxlen=n)

        self.x = deque(maxlen=n)
        self.y = deque(maxlen=n)
        self.z = deque(maxlen=n)

        # Attitude history
        self.roll = deque(maxlen=n)
        self.pitch = deque(maxlen=n)
        self.yaw = deque(maxlen=n)

        # LiDAR data
        self.sx = []
        self.sy = []
        self.sz = []

        # Connection information
        self.pose_frame = ""
        self.scan_frame = ""
        self.tf_error = ""

        self.pose_count = 0
        self.scan_count = 0

        self.last_pose = None
        self.last_scan = None

        # TF2
        self.tf_buffer = Buffer()

        self.tf_listener = TransformListener(
            self.tf_buffer,
            self,
            spin_thread=False
        )

        # BEST_EFFORT subscriber supports both BEST_EFFORT
        # and RELIABLE publishers.
        sensor_qos = QoSProfile(
            depth=20,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE
        )

        self.create_subscription(
            PoseStamped,
            self.pose_topic,
            self.pose_callback,
            sensor_qos
        )

        self.create_subscription(
            LaserScan,
            self.scan_topic,
            self.scan_callback,
            sensor_qos
        )

        self.get_logger().info(
            f"Subscribed: {self.pose_topic}, "
            f"{self.scan_topic}; map={self.map_frame}"
        )

    # ========================================================
    # QUATERNION TO EULER
    # ========================================================

    @staticmethod
    def quaternion_to_euler(q):

        x = q.x
        y = q.y
        z = q.z
        w = q.w

        norm = math.sqrt(
            x*x + y*y + z*z + w*w
        )

        if norm < 1e-12:
            return 0.0, 0.0, 0.0

        x, y, z, w = (
            x/norm,
            y/norm,
            z/norm,
            w/norm
        )

        roll = math.atan2(
            2*(w*x + y*z),
            1 - 2*(x*x + y*y)
        )

        sin_pitch = max(
            -1.0,
            min(1.0, 2*(w*y - z*x))
        )

        pitch = math.asin(sin_pitch)

        yaw = math.atan2(
            2*(w*z + x*y),
            1 - 2*(y*y + z*z)
        )

        return (
            math.degrees(roll),
            math.degrees(pitch),
            math.degrees(yaw)
        )

    # ========================================================
    # TF ROTATION MATRIX
    # ========================================================

    @staticmethod
    def rotation_matrix(q):

        x, y, z, w = q.x, q.y, q.z, q.w

        norm = math.sqrt(
            x*x + y*y + z*z + w*w
        )

        if norm < 1e-12:
            raise ValueError(
                "Invalid TF quaternion"
            )

        x, y, z, w = (
            x/norm,
            y/norm,
            z/norm,
            w/norm
        )

        return np.array([

            [
                1-2*(y*y+z*z),
                2*(x*y-z*w),
                2*(x*z+y*w)
            ],

            [
                2*(x*y+z*w),
                1-2*(x*x+z*z),
                2*(y*z-x*w)
            ],

            [
                2*(x*z-y*w),
                2*(y*z+x*w),
                1-2*(x*x+y*y)
            ]

        ])

    # ========================================================
    # POSE CALLBACK
    # ========================================================

    def pose_callback(self, msg):

        p = msg.pose.position

        roll, pitch, yaw = self.quaternion_to_euler(
            msg.pose.orientation
        )

        now = time.monotonic()

        with self.lock:

            self.t.append(
                now - self.started
            )

            self.x.append(float(p.x))
            self.y.append(float(p.y))
            self.z.append(float(p.z))

            self.roll.append(roll)
            self.pitch.append(pitch)
            self.yaw.append(yaw)

            self.pose_frame = (
                msg.header.frame_id or "unknown"
            )

            self.pose_count += 1
            self.last_pose = now

    # ========================================================
    # LIDAR CALLBACK
    # ========================================================

    def scan_callback(self, msg):

        if not msg.header.frame_id:

            with self.lock:
                self.tf_error = (
                    "LaserScan frame_id is empty"
                )

            return

        stamp = msg.header.stamp

        query_time = (
            Time()
            if stamp.sec == 0 and stamp.nanosec == 0
            else Time.from_msg(stamp)
        )

        try:

            transform = self.tf_buffer.lookup_transform(
                self.map_frame,
                msg.header.frame_id,
                query_time,
                timeout=Duration(seconds=0.02)
            )

            tr = transform.transform.translation

            R = self.rotation_matrix(
                transform.transform.rotation
            )

        except (TransformException, ValueError) as exc:

            with self.lock:
                self.tf_error = (
                    f"TF {self.map_frame} <- "
                    f"{msg.header.frame_id}: {exc}"
                )

            return

        ranges = np.asarray(
            msg.ranges,
            dtype=float
        )

        valid = (
            np.isfinite(ranges)
            &
            (ranges >= max(0.0, float(msg.range_min)))
            &
            (ranges <= float(msg.range_max))
        )

        indices = np.flatnonzero(valid)

        if indices.size > self.max_scan:

            step = math.ceil(
                indices.size / self.max_scan
            )

            indices = indices[::step]

        if indices.size:

            angles = (
                msg.angle_min
                +
                indices * msg.angle_increment
            )

            distances = ranges[indices]

            points = np.vstack((

                distances * np.cos(angles),

                distances * np.sin(angles),

                np.zeros_like(distances)

            ))

            # Transform LiDAR points into Cartographer map frame.
            points_map = (
                R @ points
                +
                np.array([
                    [tr.x],
                    [tr.y],
                    [tr.z]
                ])
            )

            sx = points_map[0].tolist()
            sy = points_map[1].tolist()
            sz = points_map[2].tolist()

        else:

            sx, sy, sz = [], [], []

        now = time.monotonic()

        with self.lock:

            self.sx = sx
            self.sy = sy
            self.sz = sz

            self.scan_frame = msg.header.frame_id

            self.scan_count += 1
            self.last_scan = now

            self.tf_error = ""

    # ========================================================
    # DATA SNAPSHOT
    # ========================================================

    def snapshot(self):

        now = time.monotonic()

        with self.lock:

            def age(value):

                if value is None:
                    return None

                return round(now - value, 2)

            return {

                "time": list(self.t),

                "x": list(self.x),
                "y": list(self.y),
                "z": list(self.z),

                "roll": list(self.roll),
                "pitch": list(self.pitch),
                "yaw": list(self.yaw),

                "scan_x": self.sx,
                "scan_y": self.sy,
                "scan_z": self.sz,

                "pose_frame": self.pose_frame,
                "scan_frame": self.scan_frame,

                "map_frame": self.map_frame,
                "tf_error": self.tf_error,

                "pose_count": self.pose_count,
                "scan_count": self.scan_count,

                "pose_age": age(self.last_pose),
                "scan_age": age(self.last_scan)

            }


# ============================================================
# WEB DASHBOARD
# ============================================================

PAGE = r"""<!DOCTYPE html>

<html>

<head>

<meta charset="utf-8">

<meta name="viewport"
content="width=device-width, initial-scale=1">

<title>Quadcopter Live Dashboard</title>

<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>

<style>

:root {

    color-scheme: light;

    --bg: #f4f6f8;
    --panel: #ffffff;
    --line: #d6dce3;
    --muted: #596579;
    --text: #202733;

}

* {
    box-sizing: border-box;
}

body {

    margin: 0;

    background: var(--bg);

    color: var(--text);

    font: 14px Arial, Helvetica, sans-serif;

}

header {

    display: flex;

    justify-content: space-between;

    align-items: center;

    padding: 15px 20px;

    background: #ffffff;

    border-bottom: 1px solid var(--line);

    gap: 12px;

    flex-wrap: wrap;

}

h1 {

    font-size: 19px;

    margin: 0;

    font-weight: 700;

}

.sub, .status, footer {

    color: var(--muted);

    font-size: 11px;

}

.pill {

    border: 1px solid var(--line);

    padding: 7px 11px;

    border-radius: 20px;

    color: var(--muted);

    background: #ffffff;

}

.pill.ok {

    color: #187a43;

    border-color: #9bc9aa;

    background: #f0faf3;

}

.pill.bad {

    color: #b42318;

    border-color: #e6aaa5;

    background: #fff5f4;

}

main {

    padding: 14px;

    display: grid;

    grid-template-columns: 1fr 1fr;

    gap: 14px;

}

.panel {

    background: #ffffff;

    border: 1px solid var(--line);

    border-radius: 8px;

    min-width: 0;

    overflow: hidden;

    box-shadow: 0 1px 2px rgba(20,30,40,.05);

}

h2 {

    font-size: 14px;

    margin: 0;

    padding: 12px 14px 0;

    color: #202733;

}

.plot {

    height: 330px;

    width: 100%;

}

.status {

    padding: 8px 14px;

    border-top: 1px solid #e5e9ee;

    overflow-wrap: anywhere;

    background: #ffffff;

}

footer {

    padding: 0 16px 16px;

}

@media(max-width:850px) {

    main {

        grid-template-columns: 1fr;

        padding: 9px;

        gap: 9px;

    }

    .plot {

        height: 290px;

    }

    header {

        padding: 12px;

    }

}

</style>

</head>

<body>

<header>

    <div>

        <h1>QUADCOPTER LIVE MONITORING</h1>

        <div class="sub">
            ROS 2 Jazzy · MAVROS · ArduPilot · Cartographer
        </div>

    </div>

    <div id="conn" class="pill">
        Connecting...
    </div>

</header>

<main>

    <section class="panel">

        <h2>01 · Local Position — X / Y / Z</h2>

        <div id="pos" class="plot"></div>

        <div id="poseStatus" class="status">
            Waiting for pose...
        </div>

    </section>


    <section class="panel">

        <h2>02 · Attitude — Roll / Pitch / Yaw</h2>

        <div id="att" class="plot"></div>

        <div class="status">
            Quaternion converted to Euler angles · Degrees
        </div>

    </section>


    <section class="panel">

        <h2>03 · LiDAR in Cartographer Map Frame</h2>

        <div id="lidar" class="plot"></div>

        <div id="scanStatus" class="status">
            Waiting for scan and TF...
        </div>

    </section>


    <section class="panel">

        <h2>04 · Live 3D Flight Trajectory</h2>

        <div id="traj" class="plot"></div>

        <div class="status">
            Coordinates from MAVROS local position pose frame
        </div>

    </section>

</main>

<footer>

    Read-only monitoring dashboard.
    No flight commands are sent.

</footer>


<script>

// ==========================================================
// MATPLOTLIB-STYLE WHITE PLOTTING THEME
// ==========================================================

const base = {

    paper_bgcolor: '#ffffff',

    plot_bgcolor: '#ffffff',

    font: {

        color: '#202733',

        size: 11,

        family: 'Arial, sans-serif'

    },

    margin: {

        l: 48,

        r: 12,

        t: 12,

        b: 42

    }

};


const ax = {

    gridcolor: '#e2e6eb',

    zerolinecolor: '#aeb7c2',

    linecolor: '#aeb7c2'

};


const line = (name, color) => ({

    x: [],

    y: [],

    mode: 'lines',

    type: 'scatter',

    name: name,

    line: {

        color: color,

        width: 1.8

    }

});


// ==========================================================
// PLOT 1: POSITION
// ==========================================================

Plotly.newPlot(

    'pos',

    [

        line('X', '#1f77b4'),

        line('Y', '#ff7f0e'),

        line('Z', '#2ca02c')

    ],

    {

        ...base,

        xaxis: {

            ...ax,

            title: 'Time (s)'

        },

        yaxis: {

            ...ax,

            title: 'Position (m)'

        },

        legend: {

            orientation: 'h'

        }

    },

    {

        responsive: true,

        displaylogo: false

    }

);


// ==========================================================
// PLOT 2: ATTITUDE
// ==========================================================

Plotly.newPlot(

    'att',

    [

        line('Roll', '#1f77b4'),

        line('Pitch', '#ff7f0e'),

        line('Yaw', '#2ca02c')

    ],

    {

        ...base,

        xaxis: {

            ...ax,

            title: 'Time (s)'

        },

        yaxis: {

            ...ax,

            title: 'Angle (degrees)'

        },

        legend: {

            orientation: 'h'

        }

    },

    {

        responsive: true,

        displaylogo: false

    }

);


// ==========================================================
// PLOT 3: LIDAR MAP
// ==========================================================

Plotly.newPlot(

    'lidar',

    [

        {

            x: [],

            y: [],

            type: 'scattergl',

            mode: 'markers',

            name: 'LiDAR points',

            marker: {

                size: 3,

                color: '#1f77b4'

            }

        }

    ],

    {

        ...base,

        xaxis: {

            ...ax,

            title: 'Map X (m)',

            scaleanchor: 'y'

        },

        yaxis: {

            ...ax,

            title: 'Map Y (m)'

        },

        showlegend: false

    },

    {

        responsive: true,

        displaylogo: false

    }

);


// ==========================================================
// PLOT 4: 3D TRAJECTORY
// ==========================================================

Plotly.newPlot(

    'traj',

    [

        {

            x: [],

            y: [],

            z: [],

            type: 'scatter3d',

            mode: 'lines',

            name: 'Trajectory',

            line: {

                color: '#1f77b4',

                width: 5

            }

        },

        {

            x: [],

            y: [],

            z: [],

            type: 'scatter3d',

            mode: 'markers',

            name: 'Current position',

            marker: {

                size: 4,

                color: '#d62728'

            }

        }

    ],

    {

        ...base,

        scene: {

            xaxis: {

                title: 'X (m)'

            },

            yaxis: {

                title: 'Y (m)'

            },

            zaxis: {

                title: 'Z (m)'

            },

            aspectmode: 'data'

        }

    },

    {

        responsive: true,

        displaylogo: false

    }

);


// ==========================================================
// WEBSOCKET CONNECTION
// ==========================================================

function connect() {

    const protocol =
        location.protocol === 'https:' ? 'wss' : 'ws';

    const ws = new WebSocket(
        `${protocol}://${location.host}/ws`
    );

    ws.onopen = () => {

        const el = document.getElementById('conn');

        el.textContent = '● Connected';

        el.className = 'pill ok';

    };


    ws.onclose = () => {

        const el = document.getElementById('conn');

        el.textContent = '● Disconnected — retrying';

        el.className = 'pill bad';

        setTimeout(connect, 1500);

    };


    ws.onerror = () => {

        ws.close();

    };


    ws.onmessage = async (event) => {

        const d = JSON.parse(event.data);

        const t = d.time;


        // POSITION

        await Plotly.update(

            'pos',

            {

                x: [t, t, t],

                y: [d.x, d.y, d.z]

            }

        );


        // ATTITUDE

        await Plotly.update(

            'att',

            {

                x: [t, t, t],

                y: [d.roll, d.pitch, d.yaw]

            }

        );


        // LIDAR

        await Plotly.update(

            'lidar',

            {

                x: [d.scan_x],

                y: [d.scan_y]

            }

        );


        // 3D TRAJECTORY

        const last = d.x.length - 1;

        await Plotly.update(

            'traj',

            {

                x: [d.x, last >= 0 ? [d.x[last]] : []],

                y: [d.y, last >= 0 ? [d.y[last]] : []],

                z: [d.z, last >= 0 ? [d.z[last]] : []]

            }

        );


        // STATUS

        const age = (value) => {

            return value === null
                ? 'No data'
                : `${value.toFixed(1)} s ago`;

        };


        document.getElementById(
            'poseStatus'
        ).textContent =

            `Messages: ${d.pose_count} | ` +
            `Frame: ${d.pose_frame || 'unknown'} | ` +
            `Last: ${age(d.pose_age)}`;


        document.getElementById(
            'scanStatus'
        ).textContent =

            `Messages: ${d.scan_count} | ` +
            `Scan: ${d.scan_frame || 'unknown'} | ` +
            `Map: ${d.map_frame} | ` +
            `Last: ${age(d.scan_age)}` +

            (d.tf_error ? ` | TF: ${d.tf_error}` : '');

    };

}

connect();

</script>

</body>

</html>
"""


# ============================================================
# FASTAPI SERVER
# ============================================================

app = FastAPI(
    title="Quadcopter Live Dashboard"
)

node = None
executor = None


@app.get("/", response_class=HTMLResponse)
async def home():

    return PAGE


@app.get("/health")
async def health():

    if node is None:

        return {
            "ros": "not_started"
        }

    return {

        "ros": "running",

        **node.snapshot()

    }


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):

    await ws.accept()

    try:

        while True:

            if node is not None:

                await ws.send_json(
                    node.snapshot()
                )

            await asyncio.sleep(0.1)

    except (WebSocketDisconnect, RuntimeError):

        pass


# ============================================================
# MAIN
# ============================================================

def main():

    global node, executor

    rclpy.init()

    node = Telemetry()

    executor = SingleThreadedExecutor()

    executor.add_node(node)

    ros_thread = threading.Thread(
        target=executor.spin,
        daemon=True
    )

    ros_thread.start()

    try:

        uvicorn.run(

            app,

            host="0.0.0.0",

            port=8000,

            log_level="info"

        )

    finally:

        executor.shutdown()

        node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == "__main__":

    main()