import cv2, rclpy, numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
rclpy.init(); n = rclpy.create_node('picker'); br = CvBridge(); st = {}
n.create_subscription(Image, '/camera/image_raw',
                      lambda m: st.update(f=cv2.resize(br.imgmsg_to_cv2(m, 'bgr8'), (320, 180))), 1)
S = 3
def click(ev, x, y, *_):
    if ev == cv2.EVENT_LBUTTONDOWN and 'f' in st:
        b, g, r = (int(v) for v in st['f'][y // S, x // S])
        h, s, v = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0]
        print(f'RGB=({r},{g},{b})  HSV=({h},{s},{v})  min-ch={min(r,g,b)} spread={max(r,g,b)-min(r,g,b)}')
cv2.namedWindow('pick'); cv2.setMouseCallback('pick', click)
while rclpy.ok():
    rclpy.spin_once(n, timeout_sec=0.03)
    if 'f' in st:
        cv2.imshow('pick', cv2.resize(st['f'], None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST))
    if cv2.waitKey(1) == ord('q'):
        break