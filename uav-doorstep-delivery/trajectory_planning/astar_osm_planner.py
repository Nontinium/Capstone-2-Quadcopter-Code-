#!/usr/bin/env python3

import argparse
import csv
import heapq
import json
import math
import sys
import time
import xml.etree.ElementTree as ET

import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

# --- Configuration -----------------------------------------------------------
CONNECTION_STRING = 'tcp:127.0.0.1:5760'
EARTH_RADIUS = 6378137.0

HOME_LAT, HOME_LON = 25.273140, 51.503390     # Al Mirqab Mall (Google pin)
GOAL_LAT, GOAL_LON = 25.271811, 51.509247     # TeaTime - Ramada Junction (Bldg 84, Zone 39, St 340, Salwa Rd)
CRUISE_ALT = 10.0                              # m above take-off

OSM_FILE = 'doha_map.osm'                      # OSM export (openstreetmap.org) or Overpass JSON
ROAD_TYPES = {                                 # drivable roads the drone may follow
    'motorway', 'motorway_link', 'trunk', 'trunk_link', 'primary', 'primary_link',
    'secondary', 'secondary_link', 'tertiary', 'tertiary_link', 'unclassified',
    'residential', 'living_street', 'service', 'road',
}
MAX_CONNECTOR = 80.0              # m, longest allowed off-road leg to/from the network
ROUTE_SIMPLIFY = 1.0              # m, max sideways deviation when simplifying the road line

WP_TOLERANCE = 1.5                # m
GOAL_TOLERANCE = 3.0              # m
CRUISE_SPEED = 6.0                # m/s
MAX_LEG = 60.0                    # m, long legs are split for progress checks

LOG_FILE = 'mirqab_roads_flight_log.csv'
PLAN_FILE = 'mirqab_roads_plan.json'


# --- Geodesy -----------------------------------------------------------------
def haversine(lat1, lon1, lat2, lon2):
    dlat, dlon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) *
         math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2)
    return 2 * EARTH_RADIUS * math.asin(math.sqrt(a))


class LocalFrame:
    """Flat east/north metres around a reference point (accurate over a few km)."""
    def __init__(self, lat0, lon0):
        self.lat0, self.lon0 = lat0, lon0
        self.k = math.cos(math.radians(lat0))

    def xy(self, lat, lon):                     # -> (east, north)
        return (math.radians(lon - self.lon0) * EARTH_RADIUS * self.k,
                math.radians(lat - self.lat0) * EARTH_RADIUS)

    def latlon(self, x, y):
        return (self.lat0 + math.degrees(y / EARTH_RADIUS),
                self.lon0 + math.degrees(x / (EARTH_RADIUS * self.k)))


# --- OpenStreetMap loading -----------------------------------------------------
def load_osm(path):
    """Return (nodes {id: (lat, lon)}, ways [(node_ids, tags)]) from .osm XML or Overpass JSON."""
    with open(path, 'rb') as f:
        head = f.read(200).lstrip()
    nodes, ways = {}, []
    if head.startswith(b'{'):
        data = json.load(open(path))
        for el in data.get('elements', []):
            if el['type'] == 'node':
                nodes[str(el['id'])] = (el['lat'], el['lon'])
        for el in data.get('elements', []):
            if el['type'] == 'way':
                ids = [str(n) for n in el.get('nodes', [])]
                for nid, g in zip(ids, el.get('geometry', [])):
                    nodes.setdefault(nid, (g['lat'], g['lon']))
                ways.append((ids, el.get('tags', {})))
    else:
        root = ET.parse(path).getroot()
        for n in root.iter('node'):
            nodes[n.get('id')] = (float(n.get('lat')), float(n.get('lon')))
        for w in root.iter('way'):
            ways.append(([nd.get('ref') for nd in w.iter('nd')],
                         {t.get('k'): t.get('v') for t in w.iter('tag')}))
    return nodes, ways


# --- Road graph + A* -------------------------------------------------------------
class RoadGraphPlanner:
    def __init__(self, path, frame):
        self.frame = frame
        nodes, ways = load_osm(path)
        self.xy = {}
        self.adj = {}
        self.segments = []                  # (a, b, LineString, road name/type)
        self.n_roads = 0
        buildings = []
        for ids, tags in ways:
            ids = [i for i in ids if i in nodes]
            if tags.get('highway') in ROAD_TYPES and len(ids) > 1:
                self.n_roads += 1
                label = tags.get('name:en') or tags.get('name') or tags['highway']
                for a, b in zip(ids, ids[1:]):
                    for n in (a, b):
                        if n not in self.xy:
                            self.xy[n] = frame.xy(*nodes[n])
                    d = math.dist(self.xy[a], self.xy[b])
                    if d == 0:
                        continue
                    self.adj.setdefault(a, []).append((b, d))   # both directions:
                    self.adj.setdefault(b, []).append((a, d))   # a drone ignores one-ways
                    self.segments.append((a, b, LineString([self.xy[a], self.xy[b]]), label))
            elif 'building' in tags and len(ids) >= 3:
                p = Polygon([frame.xy(*nodes[i]) for i in ids])
                buildings.append(p if p.is_valid else p.buffer(0))
        self.buildings = unary_union(buildings) if buildings else Polygon()
        self.tree = shapely.STRtree([s[2] for s in self.segments])
        self.road_lines = unary_union([s[2] for s in self.segments])

    def attach(self, p):
        """Closest point on any road segment to p -> (point, segment index, distance)."""
        pt = Point(p)
        i = int(self.tree.nearest(pt))
        line = self.segments[i][2]
        q = line.interpolate(line.project(pt))
        return (q.x, q.y), i, pt.distance(q)

    def plan(self, start, goal):
        (s_pt, s_i, s_d), (g_pt, g_i, g_d) = self.attach(start), self.attach(goal)
        for name, d in (('take-off', s_d), ('destination', g_d)):
            if d > MAX_CONNECTOR:
                raise RuntimeError(f"{name} is {d:.0f} m from the nearest road (max {MAX_CONNECTOR} m)")
        # temporary vertices on the attaching road segments
        adj = {k: list(v) for k, v in self.adj.items()}
        xy = dict(self.xy)
        def splice(name, pt, i):
            a, b, _, _ = self.segments[i]
            xy[name] = pt
            for n in (a, b):
                d = math.dist(pt, xy[n])
                adj.setdefault(name, []).append((n, d))
                adj.setdefault(n, []).append((name, d))
        splice('S', s_pt, s_i)
        splice('G', g_pt, g_i)
        if s_i == g_i:                                  # same segment: direct link
            d = math.dist(s_pt, g_pt)
            adj['S'].append(('G', d)); adj['G'].append(('S', d))

        h = lambda n: math.dist(xy[n], g_pt)            # straight line: admissible
        pq, best, parent, closed = [(h('S'), 0.0, 'S')], {'S': 0.0}, {'S': None}, set()
        while pq:
            _, cost, cur = heapq.heappop(pq)
            if cur in closed:
                continue
            closed.add(cur)
            if cur == 'G':
                seq = []
                while cur is not None:
                    seq.append(cur)
                    cur = parent[cur]
                seq.reverse()
                road = [xy[n] for n in seq]
                info = {'road_m': cost, 'expanded': len(closed), 'road_nodes': len(seq),
                        'entry_connector_m': s_d, 'exit_connector_m': g_d,
                        'entry_road': self.segments[s_i][3], 'exit_road': self.segments[g_i][3],
                        'roads_used': self.roads_used(road)}
                return road, info
            for nx, d in adj.get(cur, []):
                if nx in closed:
                    continue
                ng = cost + d
                if ng < best.get(nx, float('inf')):
                    best[nx], parent[nx] = ng, cur
                    heapq.heappush(pq, (ng + h(nx), ng, nx))
        raise RuntimeError("A*: take-off and destination are not connected by roads in this map")

    def roads_used(self, road):
        names = []
        for a, b in zip(road, road[1:]):
            mid = Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            lab = self.segments[int(self.tree.nearest(mid))][3]
            if not names or names[-1] != lab:
                names.append(lab)
        return names


def densify(path, max_leg=MAX_LEG):
    out = [path[0]]
    for a, b in zip(path, path[1:]):
        k = max(1, math.ceil(math.dist(a, b) / max_leg))
        out += [(a[0] + (b[0] - a[0]) * i / k, a[1] + (b[1] - a[1]) * i / k)
                for i in range(1, k + 1)]
    return out


def make_plan(start_lat, start_lon):
    frame = LocalFrame(start_lat, start_lon)
    t0 = time.time()
    P = RoadGraphPlanner(OSM_FILE, frame)
    start, goal = (0.0, 0.0), frame.xy(GOAL_LAT, GOAL_LON)
    print(f"[OSM] {P.n_roads} roads -> graph with {len(P.adj)} nodes, {len(P.segments)} segments")
    road, info = P.plan(start, goal)
    print(f"[A*] road route in {time.time() - t0:.2f}s: {info['road_m']:.1f} m along roads, "
          f"{info['expanded']} graph nodes expanded, {info['road_nodes']} road nodes")
    print(f"[A*] roads: " + " -> ".join(info['roads_used']))
    print(f"[A*] off-road legs: take-off -> {info['entry_road']} {info['entry_connector_m']:.1f} m, "
          f"{info['exit_road']} -> TeaTime pin {info['exit_connector_m']:.1f} m")
    simple = list(LineString(road).simplify(ROUTE_SIMPLIFY).coords)
    full = [start] + simple
    # the drone delivers at the road exit point (over the road, next to TeaTime)
    line = LineString(full)
    info['flight_m'] = line.length
    info['max_off_road_m'] = max(Point(p).distance(P.road_lines) for p in
                                 (line.interpolate(d) for d in range(0, int(line.length), 1)))
    conn = LineString([start, road[0]])
    info['entry_crosses_building'] = bool(conn.length > 0 and conn.intersects(P.buildings))
    print(f"[A*] flight line {info['flight_m']:.1f} m, {len(simple)} waypoints after "
          f"{ROUTE_SIMPLIFY} m simplification; take-off connector crosses a building: "
          f"{info['entry_crosses_building']}")
    route = [frame.latlon(x, y) for x, y in densify(full)]
    with open(PLAN_FILE, 'w') as f:
        json.dump({'start': [start_lat, start_lon], 'goal_requested': [GOAL_LAT, GOAL_LON],
                   'delivery_point': route[-1], 'route': route,
                   'road_polyline': [frame.latlon(x, y) for x, y in road], 'info': info}, f, indent=1)
    return route, info, P


# --- MAVLink -------------------------------------------------------------------
def connect():
    from pymavlink import mavutil
    print(f"Connecting through {CONNECTION_STRING}...")
    m = mavutil.mavlink_connection(CONNECTION_STRING, source_system=250)
    while True:
        hb = m.recv_match(type='HEARTBEAT', blocking=True, timeout=10)
        if hb is None:
            raise TimeoutError("No heartbeat from vehicle")
        if hb.type != mavutil.mavlink.MAV_TYPE_GCS and \
           hb.autopilot != mavutil.mavlink.MAV_AUTOPILOT_INVALID:
            m.target_system, m.target_component = hb.get_srcSystem(), hb.get_srcComponent()
            break
    print(f"Heartbeat from system {m.target_system}, component {m.target_component}.")
    for msg_id, hz in ((mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 10),
                       (mavutil.mavlink.MAVLINK_MSG_ID_GPS_RAW_INT, 2)):
        m.mav.command_long_send(m.target_system, m.target_component,
                                mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                msg_id, int(1e6 / hz), 0, 0, 0, 0, 0)
    return m


def latest(m, mtype, timeout=1.0):
    last = None
    while True:
        msg = m.recv_match(type=[mtype, 'STATUSTEXT'], blocking=False)
        if msg is None:
            break
        if msg.get_type() == 'STATUSTEXT':
            print(f"  [FC] {msg.text}")
        else:
            last = msg
    return last or m.recv_match(type=mtype, blocking=True, timeout=timeout)


def set_mode(m, mode, timeout=10):
    mode_id = m.mode_mapping()[mode]
    deadline = time.time() + timeout
    while time.time() < deadline:
        m.set_mode(mode_id)
        hb = m.recv_match(type='HEARTBEAT', blocking=True, timeout=1)
        if hb and hb.get_srcSystem() == m.target_system and \
           hb.get_srcComponent() == m.target_component and hb.custom_mode == mode_id:
            print(f"Confirmed mode: {mode}")
            return
    raise TimeoutError(f"Could not enter {mode}")


def wait_gps(m, timeout=120):
    print("Waiting for 3D GPS fix...")
    deadline = time.time() + timeout
    while time.time() < deadline:
        g = latest(m, 'GPS_RAW_INT', 2)
        if g and g.fix_type >= 3:
            print(f"GPS fix {g.fix_type}, {g.satellites_visible} satellites.")
            return
    raise TimeoutError("No GPS fix")


def arm(m, timeout=120):
    from pymavlink import mavutil
    print("Arming (retrying until pre-arm checks pass)...")
    deadline = time.time() + timeout
    while time.time() < deadline:
        m.arducopter_arm()
        t = time.time() + 3
        while time.time() < t:
            msg = m.recv_match(type=['HEARTBEAT', 'STATUSTEXT'], blocking=True, timeout=1)
            if msg is None:
                continue
            if msg.get_type() == 'STATUSTEXT':
                print(f"  [FC] {msg.text}")
            elif msg.get_srcSystem() == m.target_system and \
                    msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED:
                print("Vehicle is ARMED.")
                return
    raise TimeoutError("Vehicle would not arm")


def takeoff(m, alt, timeout=45):
    from pymavlink import mavutil
    print(f"Taking off to {alt:.1f} m above home...")
    m.mav.command_long_send(m.target_system, m.target_component,
                            mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, alt)
    deadline = time.time() + timeout
    while time.time() < deadline:
        p = latest(m, 'GLOBAL_POSITION_INT')
        if p and p.relative_alt / 1000.0 >= alt * 0.95:
            print("Takeoff altitude reached.")
            return
        time.sleep(0.5)
    raise TimeoutError("Takeoff did not reach target altitude")


def goto(m, lat, lon, alt):
    from pymavlink import mavutil
    m.mav.set_position_target_global_int_send(
        0, m.target_system, m.target_component,
        mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, 0b110111111000,
        int(lat * 1e7), int(lon * 1e7), alt, 0, 0, 0, 0, 0, 0, 0, 0)


def set_speed(m, speed):
    from pymavlink import mavutil
    m.mav.command_long_send(m.target_system, m.target_component,
                            mavutil.mavlink.MAV_CMD_DO_CHANGE_SPEED, 0, 1, speed, -1, 0, 0, 0, 0)


# --- Mission -------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', action='store_true', help='plan only, do not fly')
    args = ap.parse_args()

    print("=" * 72)
    print("Al Mirqab Mall -> TeaTime Ramada Junction (A* on OpenStreetMap roads)")
    print("=" * 72)

    if args.plan:
        route, info, _ = make_plan(HOME_LAT, HOME_LON)
        print(f"Delivery point: {route[-1][0]:.7f}, {route[-1][1]:.7f}")
        return 0

    m = connect()
    wait_gps(m)
    p = latest(m, 'GLOBAL_POSITION_INT', 3)
    start_lat, start_lon = p.lat / 1e7, p.lon / 1e7
    print(f"Vehicle position: {start_lat:.7f}, {start_lon:.7f} "
          f"({haversine(start_lat, start_lon, HOME_LAT, HOME_LON):.1f} m from the mall pin)")
    route, info, _ = make_plan(start_lat, start_lon)
    if info['entry_crosses_building']:
        raise RuntimeError("The leg from the take-off point to the nearest road crosses a "
                           "building - move the drone closer to a road")
    route = route[1:]
    goal_lat, goal_lon = route[-1]
    print(f"[A*] {len(route)} waypoints to delivery point {goal_lat:.7f}, {goal_lon:.7f}")

    set_mode(m, 'GUIDED')
    arm(m)
    takeoff(m, CRUISE_ALT)
    set_speed(m, CRUISE_SPEED)

    print("\n" + "=" * 68 + "\nEXECUTING A* ROUTE ALONG OSM ROADS\n" + "=" * 68)
    log, ok, t_start, prev = [], True, time.time(), (start_lat, start_lon)
    for idx, (wlat, wlon) in enumerate(route, 1):
        leg = haversine(*prev, wlat, wlon)
        limit = 20 + 3 * leg / CRUISE_SPEED
        tol = GOAL_TOLERANCE * 0.5 if idx == len(route) else WP_TOLERANCE
        print(f"--- WP{idx:02d}/{len(route)} {wlat:.6f}, {wlon:.6f} (leg {leg:.0f} m)")
        wp_t0 = last_send = time.time()
        goto(m, wlat, wlon, CRUISE_ALT)
        while True:
            if time.time() - last_send > 1.0:
                goto(m, wlat, wlon, CRUISE_ALT)
                last_send = time.time()
            p = latest(m, 'GLOBAL_POSITION_INT')
            if p is None:
                continue
            lat, lon, rel = p.lat / 1e7, p.lon / 1e7, p.relative_alt / 1000.0
            err = haversine(lat, lon, wlat, wlon)
            log.append({'time': round(time.time() - t_start, 1), 'lat': lat, 'lon': lon,
                        'rel_alt': round(rel, 2), 'wp': idx, 'wp_error': round(err, 2),
                        'goal_error': round(haversine(lat, lon, goal_lat, goal_lon), 2)})
            if err <= tol:
                print(f"    reached in {time.time() - wp_t0:4.1f}s (err {err:.2f} m, alt {rel:.1f} m)")
                break
            if time.time() - wp_t0 > limit:
                print(f"    TIMEOUT after {limit:.0f}s, still {err:.1f} m away")
                ok = False
                break
            time.sleep(0.1)
        if not ok:
            break
        prev = (wlat, wlon)

    with open(LOG_FILE, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)
    print(f"\nFlight log saved to: {LOG_FILE} ({len(log)} samples)")

    time.sleep(2)
    p = latest(m, 'GLOBAL_POSITION_INT', 3)
    flat, flon = p.lat / 1e7, p.lon / 1e7
    ferr = haversine(flat, flon, goal_lat, goal_lon)
    print("\n" + "=" * 50 + "\nGPS DESTINATION VALIDATION\n" + "=" * 50)
    print(f"Requested goal : {GOAL_LAT:.6f}, {GOAL_LON:.6f} (TeaTime pin)")
    print(f"Delivery point : {goal_lat:.6f}, {goal_lon:.6f} "
          f"({haversine(goal_lat, goal_lon, GOAL_LAT, GOAL_LON):.1f} m from pin, over the road)")
    print(f"Final position : {flat:.6f}, {flon:.6f}")
    print(f"Distance error : {ferr:.2f} m (tolerance {GOAL_TOLERANCE} m)")
    print(f"Flight time    : {time.time() - t_start:.1f} s")
    success = ok and ferr <= GOAL_TOLERANCE
    if success:
        print("SUCCESS: delivery point reached within tolerance. Landing.")
        set_mode(m, 'LAND')
    else:
        print("FAILURE: delivery point NOT reached. Returning to launch.")
        set_mode(m, 'RTL')

    from pymavlink import mavutil
    deadline = time.time() + 180
    while time.time() < deadline:
        hb = m.recv_match(type='HEARTBEAT', blocking=True, timeout=1)
        if hb and hb.get_srcSystem() == m.target_system and \
           not hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED:
            p = latest(m, 'GLOBAL_POSITION_INT')
            print(f"Vehicle landed and disarmed at {p.lat/1e7:.6f}, {p.lon/1e7:.6f} "
                  f"({haversine(p.lat/1e7, p.lon/1e7, goal_lat, goal_lon):.2f} m from delivery point).")
            return 0 if success else 1
    print("WARNING: vehicle did not disarm within 180 s")
    return 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (TimeoutError, RuntimeError, FileNotFoundError) as e:
        print(f"MISSION ABORTED: {e}")
        sys.exit(2)