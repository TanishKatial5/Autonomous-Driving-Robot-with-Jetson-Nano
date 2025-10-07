#!/usr/bin/env python3
"""
Camera Node for Autonomous Robot
Publishes camera frames to ROS topic with proper synchronization
"""

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge, CvBridgeError
from std_msgs.msg import Header
import yaml
import os

class CameraNode:
    def __init__(self):
        """Initialize camera node with ROS publishers and camera setup"""
        rospy.init_node('camera_node', anonymous=True)
        
        # Parameters
        self.camera_id = rospy.get_param('~camera_id', 0)  # 0 for CSI, or device number for USB
        self.frame_width = rospy.get_param('~frame_width', 640)
        self.frame_height = rospy.get_param('~frame_height', 480)
        self.fps = rospy.get_param('~fps', 30)
        self.camera_frame = rospy.get_param('~camera_frame', 'camera_link')
        self.calibration_file = rospy.get_param('~calibration_file', '')
        
        # Publishers
        self.image_pub = rospy.Publisher('/camera/image_raw', Image, queue_size=10)
        self.camera_info_pub = rospy.Publisher('/camera/camera_info', CameraInfo, queue_size=10)
        
        # CV Bridge for ROS-OpenCV conversion
        self.bridge = CvBridge()
        
        # Camera calibration data
        self.camera_info_msg = self.load_camera_info()
        
        # Initialize camera
        self.cap = self.initialize_camera()
        
        # Sequence number for messages
        self.seq = 0
        
        rospy.loginfo("Camera node initialized successfully")
        rospy.loginfo(f"Publishing at {self.fps} FPS, Resolution: {self.frame_width}x{self.frame_height}")
    
    def initialize_camera(self):
        """Initialize camera with proper settings for Jetson Nano"""
        try:
            # Try CSI camera first (for Jetson Nano)
            if self.camera_id == 0:
                gstreamer_pipeline = (
                    f"nvarguscamerasrc ! "
                    f"video/x-raw(memory:NVMM), "
                    f"width=(int){self.frame_width}, height=(int){self.frame_height}, "
                    f"format=(string)NV12, framerate=(fraction){self.fps}/1 ! "
                    f"nvvidconv flip-method=0 ! "
                    f"video/x-raw, width=(int){self.frame_width}, height=(int){self.frame_height}, "
                    f"format=(string)BGRx ! "
                    f"videoconvert ! "
                    f"video/x-raw, format=(string)BGR ! appsink"
                )
                cap = cv2.VideoCapture(gstreamer_pipeline, cv2.CAP_GSTREAMER)
                
                if not cap.isOpened():
                    rospy.logwarn("CSI camera not found, trying USB camera...")
                    cap = cv2.VideoCapture(0)
            else:
                # USB camera
                cap = cv2.VideoCapture(self.camera_id)
            
            # Set camera properties for USB cameras
            if cap.isOpened() and self.camera_id != 0:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce latency
            
            if not cap.isOpened():
                rospy.logerr("Failed to open camera!")
                raise Exception("Camera initialization failed")
            
            return cap
            
        except Exception as e:
            rospy.logerr(f"Camera initialization error: {e}")
            raise
    
    def load_camera_info(self):
        """Load camera calibration parameters from YAML file"""
        camera_info_msg = CameraInfo()
        camera_info_msg.header.frame_id = self.camera_frame
        camera_info_msg.width = self.frame_width
        camera_info_msg.height = self.frame_height
        
        if self.calibration_file and os.path.exists(self.calibration_file):
            try:
                with open(self.calibration_file, 'r') as f:
                    calib_data = yaml.safe_load(f)
                
                camera_info_msg.K = calib_data['camera_matrix']['data']
                camera_info_msg.D = calib_data['distortion_coefficients']['data']
                camera_info_msg.R = calib_data['rectification_matrix']['data']
                camera_info_msg.P = calib_data['projection_matrix']['data']
                camera_info_msg.distortion_model = calib_data['distortion_model']
                
                rospy.loginfo("Camera calibration loaded successfully")
            except Exception as e:
                rospy.logwarn(f"Failed to load calibration file: {e}")
                self.set_default_camera_info(camera_info_msg)
        else:
            rospy.logwarn("No calibration file provided, using default parameters")
            self.set_default_camera_info(camera_info_msg)
        
        return camera_info_msg
    
    def set_default_camera_info(self, camera_info_msg):
        """Set default camera calibration (approximate values)"""
        fx = fy = self.frame_width  # Approximate focal length
        cx = self.frame_width / 2.0
        cy = self.frame_height / 2.0
        
        camera_info_msg.K = [fx, 0, cx,
                            0, fy, cy,
                            0, 0, 1]
        camera_info_msg.D = [0, 0, 0, 0, 0]  # No distortion
        camera_info_msg.R = [1, 0, 0,
                            0, 1, 0,
                            0, 0, 1]
        camera_info_msg.P = [fx, 0, cx, 0,
                            0, fy, cy, 0,
                            0, 0, 1, 0]
        camera_info_msg.distortion_model = "plumb_bob"
    
    def create_header(self):
        """Create ROS message header with timestamp"""
        header = Header()
        header.seq = self.seq
        header.stamp = rospy.Time.now()
        header.frame_id = self.camera_frame
        self.seq += 1
        return header
    
    def publish_frame(self, frame):
        """Publish camera frame and camera info to ROS topics"""
        try:
            # Create header
            header = self.create_header()
            
            # Convert OpenCV image to ROS Image message
            img_msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            img_msg.header = header
            
            # Update camera info timestamp
            self.camera_info_msg.header = header
            
            # Publish
            self.image_pub.publish(img_msg)
            self.camera_info_pub.publish(self.camera_info_msg)
            
        except CvBridgeError as e:
            rospy.logerr(f"CV Bridge error: {e}")
    
    def run(self):
        """Main loop to capture and publish frames"""
        rate = rospy.Rate(self.fps)
        
        rospy.loginfo("Camera node running...")
        
        while not rospy.is_shutdown():
            ret, frame = self.cap.read()
            
            if ret:
                self.publish_frame(frame)
            else:
                rospy.logwarn("Failed to capture frame")
                # Try to reinitialize camera
                self.cap.release()
                rospy.sleep(1)
                self.cap = self.initialize_camera()
            
            rate.sleep()
    
    def cleanup(self):
        """Release camera resources"""
        rospy.loginfo("Shutting down camera node...")
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()

def main():
    try:
        camera_node = CameraNode()
        camera_node.run()
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        rospy.logerr(f"Camera node error: {e}")
    finally:
        if 'camera_node' in locals():
            camera_node.cleanup()

if __name__ == '__main__':
    main()
