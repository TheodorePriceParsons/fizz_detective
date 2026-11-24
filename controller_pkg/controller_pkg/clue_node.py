"""Clue reader node.
 
  /left_camera/image_raw  \
                           >-- detect face -> rectify -> CNN (18 cells) -> BoardTrack -> ClueBook -> /score_tracker
  /right_camera/image_raw /
                                 `-> /clue/board_near (Bool): a readable board is close (driver can slow down)
 
Run:  ros2 run controller_pkg clue_node --ros-args -p team_id:=TeamRed -p team_password:=multi21
This node never sends the start (0) or stop (-1) message: the driver owns the timer.
It must NOT read clues.csv (that is the answer key).
"""
import functools
import os
import time
from pathlib import Path
 
import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
 
from controller_pkg.clue import geometry as g
from controller_pkg.clue.reader import CellNet
from controller_pkg.clue.tracker import BoardTrack, ClueBook
 
SUBMIT_PERIOD_S = 0.25            # /score_tracker has queue depth 1: never publish faster than this
 
 
class CamState:
    def __init__(self):
        self.track, self.best_tex, self.best_w = None, None, 0.0
 
 
def find_model(param):
    cands = [param] if param else []
    cands.append(str(Path(__file__).resolve().parents[1] / "models" / "clue_cnn.onnx"))  # source tree
    try:
        from ament_index_python.packages import get_package_share_directory
        cands.append(os.path.join(get_package_share_directory("controller_pkg"), "models", "clue_cnn.onnx"))
    except Exception:
        pass
    for c in cands:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError(f"clue_cnn.onnx not found, tried: {cands}")
 
 
class ClueNode(Node):
    def __init__(self):
        super().__init__("clue_node")
        for k, v in {
            "team_id": "TeamName", "team_password": "password", "model_path": "",
            "cameras": ["/left_camera/image_raw", "/right_camera/image_raw"],
            "min_conf": 0.5,          # do not submit readings less confident than this
            "type_margin": 3.0,       # how clearly the type word must match one of the 8
            "min_frames": 3,          # frames a board needs before it counts as read
            "gap_s": 1.0,             # no face for this long (sim s) = the board has passed
            "max_track_s": 6.0,       # force a decision if one board stays in view this long
            "near_width": 150.0,      # face width (px) that counts as 'board near'
            "debug_dir": "",          # if set, saves the best rectified face of every board here
        }.items():
            self.declare_parameter(k, v)
        p = lambda k: self.get_parameter(k).value
 
        self.net = CellNet(find_model(p("model_path")))
        self.book = ClueBook(p("min_conf"), p("min_frames"))
        self.br = CvBridge()
        self.state, self.queue, self.near_t = {}, [], -1e9
        self.t_ready = time.monotonic() + 1.0          # let the publisher register before sending
        if p("debug_dir"):
            os.makedirs(os.path.expanduser(p("debug_dir")), exist_ok=True)
 
        self.pub = self.create_publisher(String, "/score_tracker", 10)
        self.near_pub = self.create_publisher(Bool, "/clue/board_near", 1)
        for topic in p("cameras"):
            self.state[topic] = CamState()
            self.create_subscription(Image, topic, functools.partial(self.on_image, topic=topic), 1)
        self.create_timer(SUBMIT_PERIOD_S, self.flush)
        self.create_timer(0.1, self.publish_near)
        self.get_logger().info(f"clue_node up, cameras {p('cameras')}")
 
    # ---- per frame
    def on_image(self, msg, topic):
        p = lambda k: self.get_parameter(k).value
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if t == 0.0:
            t = time.monotonic()
        bgr = self.br.imgmsg_to_cv2(msg, "bgr8")
        st = self.state[topic]
        faces = g.detect_faces(bgr)
        if faces:
            best = max(faces, key=lambda f: f.width)
            tex = g.face_to_texture(bgr, best.quad)
            if st.track is None:
                st.track, st.best_w = BoardTrack(t), 0.0
            st.track.add(self.net.predict_face(tex), best.width, t)
            if best.width > st.best_w:
                st.best_w, st.best_tex = best.width, tex
            if best.width >= p("near_width"):
                self.near_t = time.monotonic()
        tr = st.track
        if tr is not None and (t - tr.last_t > p("gap_s") or t - tr.t0 > p("max_track_s")):
            self.finish(topic, st)
 
    def finish(self, topic, st):
        res = st.track.result(self.get_parameter("type_margin").value)
        dec, why = self.book.decide(res)
        self.get_logger().info(
            f"[{topic}] board done: type_id={res.type_id} (margin {res.type_margin:.1f}) "
            f"value={res.value!r} conf={res.value_conf:.2f} frames={res.n} width={res.best_width:.0f}px"
            f" -> {'SUBMIT loc ' + str(dec['loc']) + ' via ' + dec['how'] if dec else 'skip: ' + why}")
        if dec:
            p = lambda k: self.get_parameter(k).value
            self.queue.append(f"{p('team_id')},{p('team_password')},{dec['loc']},{dec['text']}")
        dbg = self.get_parameter("debug_dir").value
        if dbg and st.best_tex is not None:
            name = f"{int(time.time())}_loc{dec['loc'] if dec else 0}_{res.value or 'none'}_{res.value_conf:.2f}.png"
            cv2.imwrite(os.path.join(os.path.expanduser(dbg), name), st.best_tex)
        st.track, st.best_tex = None, None
 
    # ---- timers
    def flush(self):
        if self.queue and time.monotonic() >= self.t_ready:
            self.pub.publish(String(data=self.queue.pop(0)))
 
    def publish_near(self):
        self.near_pub.publish(Bool(data=(time.monotonic() - self.near_t) < 0.5))
 
 
 
def main():
    rclpy.init()
    node = ClueNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
 
 
if __name__ == "__main__":
    main()
 