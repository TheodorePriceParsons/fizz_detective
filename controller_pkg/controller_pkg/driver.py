"""Competition driver.

- Paved road: PID lane following.
- Red crosswalk line: stop, wait for the pedestrian to finish crossing, go.
- Dark object close ahead (the truck is mostly black): stop until it has moved out of the way.
- After board 3: sidestep, wait at the T for the truck, scripted turn into the loop, then PID.
- Purple line: move to the next section. Each section is 'pid' or 'teleop' (param `sections`).
- 'teleop' sections: you drive, and every frame + your steering is saved to ~/il_data/<time>/.
- Score tracker: sends 'team,password,0,NA' (start timer) 1 s after launch, and
  'team,password,-1,NA' (stop timer) after run_time s if run_time > 0.

Teleop MUST be remapped so it doesn't fight this node on /cmd_vel:
  ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/teleop_cmd
"""
import csv
import os
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image
from std_msgs.msg import String

# OpenCV HSV ranges (H 0-180). Track texture: purple = RGB(255,0,255), red = RGB(244,0,0)
PURPLE = [((140, 120, 80), (165, 255, 255))]
RED = [((0, 120, 80), (8, 255, 255)), ((172, 120, 80), (180, 255, 255))]
TRUCK_STATES = ('SHIFT', 'WAIT_TRUCK', 'T_TURN', 'FOLLOW_TRUCK')
YODA_STATES = ('YODA_WAIT', 'YODA_TURN1', 'YODA_GO1', 'YODA_TURN2', 'YODA_GO2', 'YODA_END')

def colour_mask(hsv, ranges):
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        m |= cv2.inRange(hsv, lo, hi)
    return m


class Driver(Node):
    def __init__(self):
        super().__init__('driver', parameter_overrides=[Parameter('use_sim_time', value=True)])
        defaults = {
            # score tracker
            'team': 'TeamName', 'password': 'pass',
            'run_time': 0.0,      # send the stop-timer message after this many s (0 = never; Ctrl+C also tries)
            'speed': 0.8, 'kp': 1.2, 'kd': 0.7, 'max_turn': 1.5,   # PID
            'fast_speed': 0.8,    # PID speed once the truck section is done (rest of the course)
            # SAND: no road colour, the path is marked by two faint light lines (see sand_pid).
            'sand_speed': 0.5,      # tested in a texture sim: 0.3 works, 0.2 and 0.4 did not
            'sand_kp': 1.0, 'sand_kd': 0.6,
            'sand_look': 0.30,      # aim at the path centre this far ahead (m). Bigger = smoother but cuts corners
            'sand_width': 0.36,     # distance between the two sand lines (m), from the world texture
            'sand_far': 1.5,        # ignore line pixels further ahead than this (m)
            'sand_height_vertical_max': 0.63,  # ignore line pixels that are higher than this (m) in the image (e.g. the horizon)
            'sand_sat_max': 80,     # line pixels: saturation at most this (lines are whitish, sand is saturated)
            'sand_v_min': 45,       # ... and not dark
            'sand_b_min': 105,      # ... and blue channel at least this (teammate: lines > 105, grass/sand < 100)
            'sand_bottom': 0.85,    # ignore the image below this fraction of its height (robot's own body shows there)
            'sand_min_area': 25,     # blobs smaller than this (px of the 320x180 image) are sand specks
            'sand_min_len': 30,     # ... and blobs must be at least this long (px)
            'sand_max_run': 0.15,   # a line piece wider than this (m) in one slice = running ACROSS the view: skipped
            'sand_outlier': 0.12,   # drop slices more than this (m) off the centre-line fit
            'sand_lost': 0.7,       # s to keep the last steering when the lines vanish
            'sand_max_thick': 0,   # px (in the 320x180 image): grey regions thicker than this are not lines
            'sand_pid_bias': -0.10,  # + = hold the robot right of the path centre (e.g. 0.15), - = left
            'cam_fov': 120.0,       # FRONT camera horizontal FOV (deg) - must match the xacro
            'cam_aspect': 480 / 720,  # front camera image height / width in the xacro (720x480)
            'cam_h': 0.09,          # front camera height above the ground (m)
            'cam_pitch': 0.0,       # front camera tilt down (deg)
            'sat_max': 40, 'val_min': 50, 'roi': 0.5,              # road mask (roi = top of the part of the image PID looks at; bigger = look closer)
            'roi_bottom': 0.7,    # bottom of the PID strip (fraction of image height). 1.0 = bottom of the image
            'lane_bias': -0.05,     # + = hold the robot right of the road centre (e.g. 0.15), - = left
            'strip': 0.85,        # line detection only looks below this fraction of the image height
            'purple_strip': 0.5,  # purple line is looked for below this fraction of the image (earlier than red)
            'line_frac': 0.02,    # fraction of that strip that must be line-coloured to count
            'sections': ['pid', 'sand', 'yoda'],  # mode before 1st purple line, after 1st, ... ('pid', 'sand' or 'teleop')
            'start_section': 0,   # use this if you respawn further along the course
            'red_strip': 0.85,    # red crosswalk line is looked for below this fraction of the image (earlier than purple)
            'red_frac': 0.02,     # fraction of that strip that must be red to stop
            'cross_speed': 0.8,   # speed while crossing the crosswalk after the pedestrian has passed
            'approach_speed': 0.3,  # slow to this when red is in view (crosswalk coming) so the stop at the line is accurate
            'cross_time': 3.0,    # seconds to drive at cross_speed (no stopping) after 'go'
            'max_wait': 15.0,     # give up waiting for the pedestrian after this many seconds
            'road_v_max': 120,    # asphalt is dark grey; brighter greys (cars) are NOT road
            'veh_v_max': 35,      # 'very dark' pixels = vehicle (truck body/tyres are near-black)
            'veh_frac': 0.03,     # fraction of the look-ahead box that must be very dark to stop
            'veh_top': 0.6,       # top of the look-ahead box (fraction of image height); keep below the horizon/tree line
            'veh_min_h': 0.25,    # biggest dark blob must be at least this fraction of the box height (trees are a thin strip)
            'veh_clear': 1.0,     # box must stay clear this long (s) before driving on
            'veh_max_wait': 10.0, # never sit in WAIT_VEHICLE longer than this
            # pedestrian (robot is stopped at the crosswalk, so moving pixels = pedestrian)
            'ped_min_area': 0.0007,  # moving blob must cover this fraction of the image to count as the pedestrian
            'ped_center': 0.29,      # where 'in front of the robot' is, as a fraction of image width (0 = left edge, 0.5 = centre)
            'ped_side': 0.15,        # 'middle' band half-width (fraction of image width): inside = in front of the robot
            'ped_diff': 25,            # crosswalk: a pixel counts as 'moving' if it changes by more than this (grey levels)

            # Baby Yoda wait (same meaning as the crosswalk ones, but tuned separately)
            'yoda_ped_min_area': 0.0005,  # smallest moving blob that counts (fraction of the image); he is small, so lower than the crosswalk's 0.002
            'yoda_ped_center': 0.5,      # where 'in front of the robot' is (0 = left edge, 1 = right edge)
            'yoda_ped_side': 0.2,        # half-width of the middle band (fraction of the image width)
            'yoda_max_wait': 35.0,       # give up waiting and go after this many seconds
            'yoda_ped_diff': 25,         # a pixel counts as 'moving' if it changes by more than this

            # clue boards (blue frame) as landmarks
            'board_frac': 0.03,     # blue must cover this fraction of a SIDE camera image for a board to count as 'passing'
            'side_cams': True,      # count boards with the left/right cameras (False = old front-camera counting)
            'board_on': 2,          # frames in a row the board must be seen (fewer = still counts at high speed)
            'board_gap': 1.5,       # ignore any new board for this many seconds after counting one (stops double counts)
            'board_alternate': False,  # True = next board must be on the OTHER side from the last one
            # truck: wait at the T junction, then follow it
            'truck_after_board': 3, # start waiting for the truck once this many boards have gone by (0 = never)
            'truck_delay': 0.5,     # seconds of PID after that board before stopping (creep up to the T)
            'truck_wait_max': 16.0, # give up waiting for the truck after this (one truck lap is ~14 s)
            # SHIFT: sidestep right after board 3, before stopping to wait for the truck.
            # Turn out for shift_turn s, straight for shift_straight s, turn back for shift_turn s.
            # (Tried speeding these up x1.5: the robot skids more and hit board 3. Keep them slow.)
            'shift_ang': 0,      # + = shift LEFT, - = shift RIGHT (0 = no shift)
            'shift_turn': 0.2,
            'shift_straight': 0.5,
            'shift_speed': 0.3,
            'shift_rot': 0.15,       # then spin in place this many seconds (+ = LEFT, - = right) to face the truck loop
            'rot_speed': 2.0,       #   spin rate (rad/s)
            'truck_go_delay': 0.5,  # after first seeing the truck, wait this long (let it get ahead) before turning
            # Board avoidance (front camera): a big blue board frame low in the image = about to hit it.
            'avoid_frac': 0.04,     # blue blob must cover this fraction of the front image
            'avoid_gain': 1.2,      # extra turn rate (rad/s) away from the board
            'avoid_slow': 0.2,      # cap forward speed at this while avoiding
            'turn_speed': 0.3,      # scripted turn through the T: forward speed
            'turn_straight': 2.8,   #   seconds straight ahead first (into the junction)
            'turn_time': 1.5,       #   then seconds turning (only counts while actually turning)
            'turn_ang': 1.0,        #   turn rate (rad/s): + = LEFT, - = RIGHT
            # Board-3 guard during the left turn: if the LEFT camera sees a lot of blue (board close on the left),
            # stop turning and drive straight until it drops, then finish the turn. Value shown on the left tile.
            'side_close': 0.08,     # blue fraction of the left image that counts as 'too close'
            'turn_max': 8.0,        # safety: leave T_TURN after this many s no matter what
            # After the T turn: PID, capped below the truck's speed, stopping if the truck is too close.
            # After follow_time s it's plain PID (DRIVE) and the truck section is over. No scripted exit.
            'follow_speed': 0.55,   # speed cap while following (truck does 0.5: stay FASTER or it rear-ends us)
            'follow_time': 5.0,     # seconds of capped following before normal driving
            'truck_close': 0.8,     # stop if the truck's bottom edge is below this fraction of the image (too close)

            # BABY YODA sequence: purple line seen in 'sand' mode -> stop, wait for the pedestrian, turn left theta1,
            # drive v1 for t1, turn left theta2, drive v2 for t2, stop. Open loop (no odometry is allowed): turns are timed.
            'yoda_enable': True,
            'yoda_theta1': 15.0,       # deg, first left turn
            'yoda_v1': 0.7, 'yoda_t1': 5.0,
            'yoda_theta2': 65.0,       # deg, second left turn
            'yoda_v2': 0.7, 'yoda_t2': 7.0,
            'yoda_ang': 1.5,           # turn rate (rad/s) for both turns
            'yoda_turn_scale': 1.0,    # multiplies the turn times: calibrate here (>1 = turns more)
                    
        }

        for k, v in defaults.items():
            self.declare_parameter(k, v)

        self.br = CvBridge()
        self.section = self.p('start_section')
        self.state = 'DRIVE'
        self.prev_err = 0.0
        self.teleop = Twist()
        self.purple_frames = 0
        self.ignore_purple_until = 0.0
        self.ignore_red_until = 0.0
        self.wait_start = self.last_motion = 0.0
        self.veh_clear_since = None
        self.red_frac = 0.0
        self.veh_wait_start = 0.0
        self.seen_motion = False
        self.prev_gray = None
        self.ped_x, self.ped_status, self.ped_crossed = None, '', False
        self.boards = 0
        # one board counter per camera: [frames seen, frames not seen, currently visible]
        self.counters = {'front': [0, 0, False], 'left': [0, 0, False], 'right': [0, 0, False]}
        self.side_view = {'left': None, 'right': None}  # latest small side images for the debug window
        self.side_blue = {'front': 0.0, 'left': 0.0, 'right': 0.0}  # latest blue fraction per camera
        self.turn_last_t, self.turn_arc, self.guarding = 0.0, 0.0, False
        self.last_board_t, self.last_board_cam = -1e9, None
        self.truck_trigger_t, self.truck_done = None, False
        self.truck_info = ''
        self.truck_seen_t, self.turn_start, self.follow_start = None, 0.0, 0.0
        self.shift_start = 0.0
        self.writer, self.out, self.n = None, None, 0

        self.yoda_done, self.yoda_t0 = False, 0.0

        self.cmd = self.create_publisher(Twist, '/cmd_vel', 1)
        self.score = self.create_publisher(String, '/score_tracker', 1)
        self.t_launch, self.timer_started, self.timer_stopped = time.monotonic(), False, False
        self.create_timer(0.2, self.score_timer)
        self.create_subscription(Twist, '/teleop_cmd', self.on_teleop, 1)
        self.create_subscription(Image, '/camera/image_raw', self.on_image, 1)
        # Side cameras (custom robot). Need the ros_gz_bridge command running for these topics.
        self.create_subscription(Image, '/left_camera/image_raw', lambda m: self.on_side(m, 'left'), 1)
        self.create_subscription(Image, '/right_camera/image_raw', lambda m: self.on_side(m, 'right'), 1)
        self.get_logger().info(f'starting in section {self.section}: {self.mode()}')

    # ---------- helpers ----------
    def p(self, k):
        return self.get_parameter(k).value

    def now(self):
        # Wall-clock time. The NPCs' own pauses (e.g. the pedestrian's 2 s wait) use wall time too,
        # and this keeps working even if /clock isn't coming through (sim time would be stuck at 0).
        return time.monotonic()

    def mode(self):
        s = self.p('sections')
        return s[min(self.section, len(s) - 1)]

    def on_teleop(self, msg):
        self.teleop = msg

    def colour_frac(self, hsv, ranges, start):
        strip = hsv[int(hsv.shape[0] * start):]
        return cv2.countNonZero(colour_mask(strip, ranges)) / float(strip.shape[0] * strip.shape[1])

    # ---------- score tracker timer ----------
    def send_score(self, loc):
        self.score.publish(String(data=f"{self.p('team')},{self.p('password')},{loc},NA"))

    def score_timer(self):
        """Start the competition timer 1 s after launch (publisher needs time to connect);
        stop it after run_time s if run_time > 0."""
        up = time.monotonic() - self.t_launch
        if not self.timer_started and up > 1.0:
            self.send_score(0)
            self.timer_started = True
            self.get_logger().info('score tracker: timer started')
        rt = self.p('run_time')
        if self.timer_started and not self.timer_stopped and rt > 0 and up > rt + 1.0:
            self.stop_timer()

    def stop_timer(self):
        if self.timer_started and not self.timer_stopped:
            self.send_score(-1)
            self.timer_stopped = True
            self.get_logger().info('score tracker: timer stopped')

    # ---------- main loop: one step per camera frame ----------
    def on_image(self, msg):
        t = self.now()
        raw = self.br.imgmsg_to_cv2(msg, 'bgr8')
        frame = cv2.resize(raw, (320, 180))
        self.clean = frame.copy()

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        purple = self.colour_frac(hsv, PURPLE, self.p('purple_strip')) > self.p('line_frac')
        self.red_frac = self.colour_frac(hsv, RED, self.p('red_strip'))
        red = self.red_frac > self.p('red_frac')
        crossing = t < self.ignore_red_until  # just got the go-ahead at the crosswalk
        # Any red in the lower half = crosswalk ahead. The pedestrian there is handled by WAIT_PED,
        # so the vehicle check is switched off (otherwise the pedestrian looks like a 'vehicle').
        near_cross = self.colour_frac(hsv, RED, 0.5) > 0.003

        # Purple line: needs 3 frames in a row, then ignored for 3 s so one line counts once.
        if t > self.ignore_purple_until:
            self.purple_frames = self.purple_frames + 1 if purple else 0
            if self.purple_frames >= 3:
                self.section += 1
                self.purple_frames, self.ignore_purple_until = 0, t + 3.0
                self.get_logger().info(f'purple line -> section {self.section}: {self.mode()}')

        if not self.p('side_cams'):
            self.count_boards(hsv, 'front')

        purple_hit = False
        if t > self.ignore_purple_until:
            self.purple_frames = self.purple_frames + 1 if purple else 0
            if self.purple_frames >= 3:
                purple_hit = self.mode() == 'sand'      # purple line seen WHILE already in sand mode
                self.section += 1
                self.purple_frames, self.ignore_purple_until = 0, t + 3.0
                self.get_logger().info(f'purple line -> section {self.section}: {self.mode()}')

        if self.mode() == 'yoda' and self.p('yoda_enable') and not self.yoda_done and self.state == 'DRIVE':
            self.yoda_done = True
            self.state, self.wait_start = 'YODA_WAIT', t
            self.last_motion = t
            self.seen_motion, self.prev_gray, self.ped_x, self.ped_crossed = False, None, None, False
            self.get_logger().info('purple line in sand: stopping for Baby Yoda')

        # Truck: after board N, creep for truck_delay s, then stop at the T and wait for the truck.
        if (not self.truck_done and self.truck_trigger_t is None and self.p('truck_after_board') > 0
                and self.boards >= self.p('truck_after_board')):
            self.truck_trigger_t = t
            self.get_logger().info(f'board {self.boards} passed: truck section')
        if (self.state == 'DRIVE' and self.mode() == 'pid' and self.truck_trigger_t is not None
                and not self.truck_done and t - self.truck_trigger_t > self.p('truck_delay')):
            self.state, self.shift_start = 'SHIFT', t
            self.get_logger().info('board 3 passed: shifting over before the T')

        # Red crosswalk line (only while PID is driving).
        # (also overrides WAIT_VEHICLE: the pedestrian's dark clothes can trip the vehicle check first)
        if self.state in ('DRIVE', 'WAIT_VEHICLE') and self.mode() == 'pid' and red and not crossing:
            self.state = 'WAIT_PED'
            self.wait_start = self.last_motion = t
            self.seen_motion, self.prev_gray, self.ped_x, self.ped_crossed = False, None, None, False
            self.get_logger().info('crosswalk: waiting for pedestrian')

        # Vehicle close ahead (only while PID is driving, not at the crosswalk, and not after the truck section:
        # past the loop the dark trees ahead trip it and there is no vehicle left to stop for).
        vehicle = self.vehicle_ahead(hsv, frame) and not crossing and not near_cross and not self.truck_done
        if self.state == 'DRIVE' and self.mode() == 'pid' and vehicle:
            self.state, self.veh_clear_since, self.veh_wait_start = 'WAIT_VEHICLE', None, t
            self.get_logger().info('vehicle ahead: stopping')

        if self.state in TRUCK_STATES:
            tw = self.truck_step(hsv, frame, t)
        elif self.state == 'WAIT_VEHICLE':
            tw = Twist()
            if vehicle:
                self.veh_clear_since = None
            elif self.veh_clear_since is None:
                self.veh_clear_since = t
            elif t - self.veh_clear_since > self.p('veh_clear'):
                self.state = 'DRIVE'
                self.get_logger().info('vehicle gone: go')
            if self.state == 'WAIT_VEHICLE' and t - self.veh_wait_start > self.p('veh_max_wait'):
                self.state = 'DRIVE'
                self.get_logger().warn('vehicle wait timed out, going anyway')
        elif self.state == 'WAIT_PED':
            tw = Twist()  # stand still
            if self.pedestrian_clear(frame, t):
                self.state = 'DRIVE'
                self.ignore_red_until = t + self.p('cross_time')  # drive over both red lines without stopping
                self.get_logger().info('crosswalk clear: go')
        elif self.state in YODA_STATES:
            tw = self.yoda_step(frame, t)
        elif self.mode() == 'pid':
            tw = self.pid(hsv, frame)
            if crossing and tw.linear.x > 0:
                tw.linear.x = self.p('cross_speed')
            elif near_cross and tw.linear.x > 0:  # crosswalk coming up: slow down before the red line
                tw.linear.x = min(tw.linear.x, self.p('approach_speed'))
        elif self.mode() == 'sand':
            tw = self.sand_pid(hsv, frame)
        else:  # 'teleop': you drive, we record
            tw = self.teleop
            self.record(raw, tw)

        if self.mode() in ('pid', 'sand') and tw.linear.x > 0 and self.state not in YODA_STATES:
             tw = self.avoid_board(hsv, frame, tw)
        self.cmd.publish(tw)
        self.show(frame, purple, red)

    # ---------- behaviours ----------
    def pid(self, hsv, frame):
        h, w = hsv.shape[:2]
        y0 = int(h * self.p('roi'))
        y1 = int(h * self.p('roi_bottom'))
        # road (grey) + white lines have ~zero saturation; grass and sand are saturated
        # Brighter greys (~150, e.g. car paint) are excluded so parked/moving cars don't look like road.
        sub = hsv[y0:y1]
        low_sat = sub[..., 1] <= self.p('sat_max')
        v = sub[..., 2]
        road = (v >= self.p('val_min')) & (v <= self.p('road_v_max'))
        mask = ((low_sat & (road | (v >= 200))) * 255).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        
        # keep only the largest connected patch of road
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n > 1:  # label 0 is the background, so n == 1 means nothing was found
            biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            mask = ((labels == biggest) * 255).astype(np.uint8)
                
        frame[y0:y1][mask > 0] = (0.5 * frame[y0:y1][mask > 0] + (0, 127, 0)).astype(np.uint8)

        tw = Twist()
        if cv2.countNonZero(mask) > 0.05 * mask.size:
            M = cv2.moments(mask, binaryImage=True)
            cx = M['m10'] / M['m00']
            err = (cx - w / 2) / (w / 2) + self.p('lane_bias')  # -1 road is left ... +1 road is right
            turn = -(self.p('kp') * err + self.p('kd') * (err - self.prev_err))
            tw.linear.x = self.p('fast_speed') if self.truck_done else self.p('speed')
            tw.angular.z = float(np.clip(turn, -self.p('max_turn'), self.p('max_turn')))
            self.prev_err = err
            cv2.circle(frame, (int(cx), (y0 + y1) // 2), 6, (0, 0, 255), -1)
        else:  # lost the road: stop and turn toward where it was
            tw.angular.z = -0.5 * float(np.sign(self.prev_err) or 1.0)
        return tw

    def sand_pid(self, hsv, frame):
        """Sand: follow the two faint light lines, worked out on the GROUND (bird's-eye), not in the image.
        1. Line pixels = whitish (low saturation) AND blue >= sand_b_min, above sand_bottom; keep only big, long blobs.
        2. Each line pixel -> ground point (m ahead, m left) from the front camera geometry
           (cam_fov, cam_h, cam_pitch; cam_aspect = image height/width of the camera itself).
        3. In 5 cm slices ahead: each line piece is either the left line (centre = piece - half width) or
           the right line (centre = piece + half width). Take the reading closest to where last frame's fit
           says the centre is. Pieces wider than sand_max_run = a line running ACROSS the view: skipped.
        4. Straight-line fit of the centre vs distance, steer to the point sand_look m ahead (pure pursuit).
        Lines lost briefly: keep the last steering for sand_lost s; lost longer: stop and turn slowly."""
        h, w = hsv.shape[:2]
        fx = (w / 2.0) / np.tan(np.radians(self.p('cam_fov')) / 2.0)
        fy = (h / 2.0) / (self.p('cam_aspect') * np.tan(np.radians(self.p('cam_fov')) / 2.0))
        horizon = h / 2.0 - fy * np.tan(np.radians(self.p('cam_pitch')))  # image row of the horizon
        y0 = int(h * self.p('sand_height_vertical_max')) #min(max(int(horizon + fy * self.p('cam_h') / self.p('sand_far')), 0), h - 1)  # rows nearer than sand_far
        y1 = max(int(h * self.p('sand_bottom')), y0 + 1)  # below this the camera sees the robot's own body
        sat = cv2.blur(hsv[y0:y1, :, 1], (2, 2))
        mask = ((sat <= self.p('sand_sat_max')) & (hsv[y0:y1, :, 2] >= self.p('sand_v_min'))
                & (self.clean[y0:y1, :, 0] >= self.p('sand_b_min'))).astype(np.uint8)  # lines: whitish AND blue >= 105

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))   # heal speckled patches into one solid blob
        k = int(self.p('sand_max_thick'))
        if k > 0:
            el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            patch = cv2.morphologyEx(mask, cv2.MORPH_OPEN, el)                       # survives only where the grey is >= k px thick
            mask[cv2.dilate(patch, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k + 4, k + 4))) > 0] = 0
                
        
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        good = ((stats[:, cv2.CC_STAT_AREA] >= self.p('sand_min_area'))
                & (np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= self.p('sand_min_len')))
        good[0] = False
        frame[y0:y1][good[labels]] = (255, 0, 255)  # debug: line pixels in magenta
        cv2.line(frame, (0, y1), (w, y1), (255, 0, 255), 1)  # debug: bottom of the sand search area

        if not hasattr(self, 'sand_fit'):
            self.sand_fit, self.sand_seen_t, self.sand_last_turn = (0.0, 0.0), 0.0, 0.0
        a, b = self.sand_fit
        half, step = self.p('sand_width') / 2.0, 0.05
        # all line pixels -> ground points
        vs, us = np.nonzero(good[labels])
        vs = vs + y0
        ok = vs > horizon + 1
        vs, us = vs[ok].astype(np.float32), us[ok].astype(np.float32)
        ahead = self.p('cam_h') * fy / (vs - horizon)       # metres in front of the camera
        left = -(us - w / 2.0) * ahead / fx                 # metres to the left
        slices = {}  # slice index -> centre estimate
        k_all = np.floor(ahead / step).astype(int)
        for s in np.unique(k_all):
            ls = np.sort(left[k_all == s])
            d = (s + 0.5) * step
            runs = np.split(ls, np.nonzero(np.diff(ls) > 0.03)[0] + 1)
            xs = [float(np.median(r)) for r in runs if r.size >= 2 and r[-1] - r[0] < self.p('sand_max_run')]
            if not xs:
                continue
            pred = a + b * d                                # where the centre should be (last frame's fit)
            # each line piece is either a left line (centre = x - half) or a right line (centre = x + half):
            # take whichever reading is closest to the prediction, then average the readings that agree
            cands = [x - half for x in xs] + [x + half for x in xs]
            best = min(cands, key=lambda c: abs(c - pred))
            agree = [c for c in cands if abs(c - best) < 0.06]
            slices[int(s)] = float(np.mean(agree))
            for x in xs:
                cv2.circle(frame, (int(w / 2.0 - x * fx / d), int(horizon + self.p('cam_h') * fy / d)), 2, (0, 255, 255), -1)
        fs = [(s + 0.5) * step for s in slices]
        cs = list(slices.values())

        tw = Twist()
        now = self.now()
        if len(fs) >= 2:
            fs, cs = np.array(fs), np.array(cs)
            for _ in range(2):                              # fit, drop slices far off the fit, fit again
                W = 1.0 / fs                                # closer slices count more
                A = np.stack([np.ones(len(fs)), fs], axis=1)
                a, b = np.linalg.lstsq(A * W[:, None], cs * W, rcond=None)[0]
                ok = np.abs(cs - (a + b * fs)) < self.p('sand_outlier')
                if ok.all() or ok.sum() < 2:
                    break
                fs, cs = fs[ok], cs[ok]
            self.sand_fit, self.sand_seen_t = (float(a), float(b)), now
            L, v = self.p('sand_look'), self.p('sand_speed')
            y = a + b * L + self.p('sand_pid_bias')            # path centre sand_look m ahead (m to the left)
            tw.linear.x = v
            tw.angular.z = float(np.clip(self.p('sand_kp') * 2.0 * v * y / (L * L), -self.p('max_turn'), self.p('max_turn')))
            self.sand_last_turn = tw.angular.z
            self.prev_err = -y
            u, vv = w / 2.0 - y * fx / L, horizon + self.p('cam_h') * fy / L
            if 0 <= u < w and 0 <= vv < h:
                cv2.circle(frame, (int(u), int(vv)), 5, (0, 0, 255), -1)  # debug: aim point
        elif now - self.sand_seen_t < self.p('sand_lost'):  # lost for a moment: keep going the same way, slower
            tw.linear.x = 0.5 * self.p('sand_speed')
            tw.angular.z = self.sand_last_turn
        else:  # lost: stop and turn slowly the way we were turning
            tw.angular.z = 0.5 * float(np.sign(self.sand_last_turn) or 1.0)
            self.sand_fit = (0.0, 0.0)
        return tw

    def vehicle_ahead(self, hsv, frame):
        """Truck = one big, solid, near-black blob in the look-ahead box.
        Background trees only make small specks / a thin strip along the top of the box,
        so keep just the biggest connected blob and require it to be big AND tall."""
        h, w = hsv.shape[:2]
        y1, y2, x1, x2 = int(self.p('veh_top') * h), int(self.p('strip') * h), int(0.2 * w), int(0.8 * w)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 1)
        box = hsv[y1:y2, x1:x2]
        dark = ((box[..., 2] <= self.p('veh_v_max')) & (box[..., 1] <= 80)).astype(np.uint8)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # wipe out single specks
        n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
        if n <= 1:  # label 0 is the background, so no blobs at all
            return False
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))  # biggest blob
        frame[y1:y2, x1:x2][labels == i] = (0, 0, 255)       # debug: biggest blob painted red
        big = stats[i, cv2.CC_STAT_AREA] > self.p('veh_frac') * dark.size
        tall = stats[i, cv2.CC_STAT_HEIGHT] > self.p('veh_min_h') * dark.shape[0]
        return bool(big and tall)

    def pedestrian_clear(self, frame, t, yoda=False):
        """Robot is stopped, so pixels that change between frames = the pedestrian moving.
        Wait until he has walked ACROSS in front of us (seen in the middle band), then go the
        moment he leaves the middle on the far side.
        yoda=False uses the crosswalk parameters (ped_*, max_wait); yoda=True uses the yoda_ ones."""
        pre = 'yoda_' if yoda else ''
        q = lambda name: self.p(pre + name)

        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        h, w = gray.shape
        if self.prev_gray is not None:
            motion = (cv2.absdiff(gray, self.prev_gray) > q('ped_diff')).astype(np.uint8)
            motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, labels, stats, cents = cv2.connectedComponentsWithStats(motion, connectivity=8)
            if n > 1:
                i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                if stats[i, cv2.CC_STAT_AREA] > q('ped_min_area') * motion.size:
                    self.seen_motion, self.last_motion, self.ped_x = True, t, float(cents[i][0])
                    x, y, bw, bh = (int(v) for v in stats[i, :4])
                    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (255, 0, 255), 2)  # debug: pedestrian box
        self.prev_gray = gray

        band = q('ped_side') * w
        mid = q('ped_center') * w
        middle = self.ped_x is not None and abs(self.ped_x - mid) <= band
        if middle:
            self.ped_crossed = True  # he is walking in front of us right now
        cv2.line(frame, (int(mid - band), 0), (int(mid - band), h), (255, 0, 255), 1)  # middle band edges
        cv2.line(frame, (int(mid + band), 0), (int(mid + band), h), (255, 0, 255), 1)
        if not self.seen_motion:
            self.ped_status = 'ped: not seen'
        elif middle:
            self.ped_status = 'ped: IN FRONT'
        else:
            self.ped_status = 'ped: side, passed' if self.ped_crossed else 'ped: side, waiting for him to cross'

        if t - self.wait_start > q('max_wait'):
            self.get_logger().warn('pedestrian wait timed out, going anyway')
            return True
        return self.ped_crossed and self.ped_x is not None and not middle
    def sim_now(self):
        """Sim time in s. Commanded speeds act in sim time, so timed moves use this, not wall time."""
        s = self.get_clock().now().nanoseconds * 1e-9
        return s if s > 0 else time.monotonic()

    def yoda_next(self, state):
        self.state, self.yoda_t0 = state, self.sim_now()
        self.get_logger().info(f'baby yoda sequence: {state}')

    def yoda_step(self, frame, t):
        """Stop, wait for the pedestrian to cross, turn left theta1, drive v1 for t1,
        turn left theta2, drive v2 for t2, stop."""
        tw = Twist()
        if self.state == 'YODA_END':
            return tw                                       # stopped for good
        if self.state == 'YODA_WAIT':
            if self.pedestrian_clear(frame, t, True):
                self.yoda_next('YODA_TURN1')
            return tw
        ang = max(abs(self.p('yoda_ang')), 1e-3)
        turn1 = np.radians(self.p('yoda_theta1')) / ang * self.p('yoda_turn_scale')
        turn2 = np.radians(self.p('yoda_theta2')) / ang * self.p('yoda_turn_scale')
        plan = {  # state: (duration s, forward m/s, turn rad/s (+ = left), next state)
            'YODA_TURN1': (turn1, 0.0, ang, 'YODA_GO1'),
            'YODA_GO1': (self.p('yoda_t1'), self.p('yoda_v1'), 0.0, 'YODA_TURN2'),
            'YODA_TURN2': (turn2, 0.0, ang, 'YODA_GO2'),
            'YODA_GO2': (self.p('yoda_t2'), self.p('yoda_v2'), 0.0, 'YODA_END'),
        }
        dur, vx, wz, nxt = plan[self.state]
        if self.sim_now() - self.yoda_t0 >= dur:
            self.yoda_next(nxt)
            return self.yoda_step(frame, t)                 # start the next phase on this same frame
        tw.linear.x, tw.angular.z = vx, wz
        return tw
    
    def on_side(self, msg, side):
        """Side cameras only count clue boards (and feed the debug window)."""
        small = cv2.resize(self.br.imgmsg_to_cv2(msg, 'bgr8'), (320, 180))
        if self.p('side_cams'):
            self.count_boards(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), side)
        self.side_view[side] = small

    def count_boards(self, hsv, cam):
        """Clue boards have a saturated blue frame. Count one each time a big blue patch
        has been in this camera's view (board_on+ frames) and then leaves it (5+ frames)."""
        blue = cv2.inRange(hsv, (105, 150, 50), (130, 255, 255))
        self.side_blue[cam] = cv2.countNonZero(blue) / float(blue.size)
        now = self.side_blue[cam] > self.p('board_frac')
        c = self.counters[cam]
        c[0] = c[0] + 1 if now else 0
        c[1] = c[1] + 1 if not now else 0
        if not c[2] and c[0] >= self.p('board_on'):
            c[2] = True
        elif c[2] and c[1] >= 5:
            c[2] = False
            t = self.now()
            if t - self.last_board_t < self.p('board_gap'):
                self.get_logger().info(f'{cam}: board ignored (only {t - self.last_board_t:.1f}s after the last one)')
            elif self.p('board_alternate') and cam == self.last_board_cam:
                self.get_logger().info(f'{cam}: board ignored (same side as the last one)')
            else:
                self.boards += 1
                self.last_board_t, self.last_board_cam = t, cam
                self.get_logger().info(f'passed clue board #{self.boards} ({cam} camera)')

    def avoid_board(self, hsv, frame, tw):
        """Safety layer on top of EVERY driving state (PID, sidestep, T turn, follow):
        if a clue board's blue frame is big and low in the front view, steer away from it and slow down."""
        h, w = hsv.shape[:2]
        blue = cv2.inRange(hsv, (105, 150, 50), (130, 255, 255))
        n, labels, stats, cents = cv2.connectedComponentsWithStats(blue, connectivity=8)
        if n <= 1:
            return tw
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < self.p('avoid_frac') * blue.size or y + bh < 0.5 * h:
            return tw
        side = 1.0 if cents[i][0] < w / 2 else -1.0       # board on the left -> turn right (negative)
        tw.angular.z = float(np.clip(tw.angular.z - side * self.p('avoid_gain'), -self.p('max_turn'), self.p('max_turn')))
        tw.linear.x = min(tw.linear.x, self.p('avoid_slow'))
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (255, 255, 0), 2)
        cv2.putText(frame, 'AVOID BOARD', (x, max(y - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        return tw

    def find_truck(self, hsv, frame):
        """Biggest near-black blob below the horizon. Returns (centre_x, bottom_y, height) or None."""
        h, w = hsv.shape[:2]
        y1, y2 = int(0.35 * h), int(self.p('strip') * h)
        reg = hsv[y1:y2]
        dark = ((reg[..., 2] <= self.p('veh_v_max')) & (reg[..., 1] <= 80)).astype(np.uint8)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, cents = cv2.connectedComponentsWithStats(dark, connectivity=8)
        best = None
        for i in range(1, n):
            x, y, bw, bh, area = (int(v) for v in stats[i])
            bottom = y1 + y + bh
            # trees/backdrop: a thin strip that ends near the horizon. Truck: sits lower, on the road.
            if area < 0.004 * dark.size or bottom < 0.55 * h or bh < 0.08 * h:
                continue
            if best is None or area > best[3]:
                best = (float(cents[i][0]), bottom, bh, area, (x, y1 + y, bw, bh))
        if best is None:
            return None
        x, y, bw, bh = best[4]
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (255, 0, 255), 2)  # debug: truck box
        return best[:3]

    def truck_step(self, hsv, frame, t):
        """SHIFT: sidestep away from board 3, spin to face the loop.
        WAIT_TRUCK: stand still at the T until the truck shows up, then give it truck_go_delay s.
        T_TURN: scripted turn through the junction (no camera steering, so no chasing the truck into the sign).
        FOLLOW_TRUCK: PID capped at follow_speed, stop if the truck is too close; after follow_time -> DRIVE."""
        h, w = hsv.shape[:2]
        truck = self.find_truck(hsv, frame)
        tw = Twist()
        if self.state == 'SHIFT':
            e, a = t - self.shift_start, self.p('shift_ang')
            t1, t2 = self.p('shift_turn'), self.p('shift_straight')
            tr = self.p('shift_rot')
            if a == 0:
                t1 = t2 = 0.0
            if e >= 2 * t1 + t2 + abs(tr):
                self.state, self.wait_start = 'WAIT_TRUCK', t
                self.get_logger().info('at the T: waiting for the truck')
                return tw
            if e >= 2 * t1 + t2:              # spin in place toward the loop
                tw.angular.z = float(np.sign(tr) * self.p('rot_speed'))
                self.truck_info = f'rotate {e - 2 * t1 - t2:.1f}s'
                return tw
            tw.linear.x = self.p('shift_speed')
            if e < t1:
                tw.angular.z = float(a)       # turn out
            elif e >= t1 + t2:
                tw.angular.z = -float(a)      # turn back to the original heading
            self.truck_info = f'shift {"left" if a > 0 else "right"} {e:.1f}s'
            return tw
        if self.state == 'WAIT_TRUCK':
            if truck is not None and self.truck_seen_t is None:
                self.truck_seen_t = t
                self.get_logger().info('truck spotted')
            if self.truck_seen_t is not None:
                self.truck_info = f'truck: seen, going in {self.p("truck_go_delay") - (t - self.truck_seen_t):.1f}s'
                if t - self.truck_seen_t > self.p('truck_go_delay'):
                    self.state, self.turn_start = 'T_TURN', t
                    self.turn_last_t, self.turn_arc, self.guarding = t, 0.0, False
                    self.get_logger().info('turning through the T')
            else:
                self.truck_info = f'truck: waiting {t - self.wait_start:.0f}s'
                if t - self.wait_start > self.p('truck_wait_max'):
                    self.state, self.truck_done = 'DRIVE', True
                    self.get_logger().warn('truck wait timed out, back to PID')
            return tw
        if self.state == 'T_TURN':
            e = t - self.turn_start
            dt, self.turn_last_t = t - self.turn_last_t, t
            close = self.side_blue['left'] > self.p('side_close')
            if e < self.p('turn_straight'):
                tw.linear.x = self.p('turn_speed')
                self.truck_info = f'truck: T straight {e:.1f}s'
            elif self.turn_arc < self.p('turn_time') and e < self.p('turn_max'):
                tw.linear.x = self.p('turn_speed')
                if close:            # board 3 right next to the left wheel: straighten out, turn later
                    if not self.guarding:
                        self.get_logger().info(f'board close on the left ({self.side_blue["left"] * 100:.0f}%): straightening')
                    self.guarding = True
                    self.truck_info = 'truck: T turn PAUSED (board close)'
                else:
                    self.guarding = False
                    tw.angular.z = float(self.p('turn_ang'))
                    self.turn_arc += dt   # only real turning counts toward turn_time
                    self.truck_info = f'truck: T turning {self.turn_arc:.1f}/{self.p("turn_time"):.1f}s'
            else:
                self.state, self.follow_start = 'FOLLOW_TRUCK', t
                self.get_logger().info('turn done: following truck with PID')
            return tw
        # FOLLOW_TRUCK
        followed = t - self.follow_start
        if followed > self.p('follow_time'):
            self.state, self.truck_done = 'DRIVE', True
            self.get_logger().info('truck section done: normal PID driving')
            return self.pid(hsv, frame)
        if truck is not None and truck[1] > self.p('truck_close') * h:
            self.truck_info = 'truck: TOO CLOSE'
            return tw
        tw = self.pid(hsv, frame)
        tw.linear.x = min(tw.linear.x, self.p('follow_speed'))
        self.truck_info = f'truck: following (PID) {followed:.1f}s'
        return tw

    def record(self, raw, tw):
        if tw.linear.x <= 0:  # only learn from driving forward
            return
        if self.writer is None:
            self.out = os.path.expanduser(f'~/il_data/{int(time.time())}')
            os.makedirs(self.out)
            self.file = open(f'{self.out}/labels.csv', 'w')
            self.writer = csv.writer(self.file)
            self.get_logger().info(f'recording to {self.out}')
        name = f'{self.n:06d}.png'
        cv2.imwrite(f'{self.out}/{name}', cv2.resize(raw, (160, 90)))
        self.writer.writerow([name, tw.angular.z])
        self.file.flush()
        self.n += 1
        if self.n % 100 == 0:
            self.get_logger().info(f'{self.n} frames saved')

    def show(self, frame, purple, red):
        h = frame.shape[0]
        cv2.line(frame, (0, int(h * self.p('strip'))), (frame.shape[1], int(h * self.p('strip'))), (255, 255, 0), 1)
        cv2.line(frame, (0, int(h * self.p('red_strip'))), (frame.shape[1], int(h * self.p('red_strip'))), (0, 0, 255), 1)
        label = f'{self.state} | sec {self.section}: {self.mode()}'
        label += ' | PURPLE' if purple else ''
        label += f' | red {self.red_frac * 100:.1f}%' + (' STOP' if red else '')
        label += f' | boards {self.boards}'
        if self.state == 'WAIT_PED':
            label += ' | ' + self.ped_status
        if self.state in TRUCK_STATES:
            label += ' | ' + self.truck_info
        if self.writer is not None and self.mode() == 'teleop':
            label += f' | REC {self.n}'
        cv2.putText(frame, label, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        view = cv2.resize(frame, (640, 360))
        if self.p('side_cams'):  # left | right camera strip under the main view, board-seen in green
            tiles = []
            for side in ('left', 'right'):
                img = self.side_view[side]
                tile = np.zeros((180, 320, 3), np.uint8) if img is None else img.copy()
                seen = self.counters[side][2]
                txt = f'{side}: ' + ('no image (bridge running?)' if img is None else ('BOARD' if seen else '-'))
                txt += f' blue {self.side_blue[side] * 100:.1f}%'
                cv2.putText(tile, txt, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0) if seen else (0, 255, 255), 1)
                tiles.append(tile)
            view = np.vstack([view, np.hstack(tiles)])
        cv2.imshow('driver', view)
        cv2.waitKey(1)


def main():
    rclpy.init()
    node = Driver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.stop_timer()   # best effort: may not get out if ROS is already shutting down
        except Exception:
            pass
        if node.writer is not None:
            node.file.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
