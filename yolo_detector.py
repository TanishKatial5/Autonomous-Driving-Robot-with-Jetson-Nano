#!/usr/bin/env python3
"""
YOLO Object Detection Node with TensorRT Optimization
Subscribes to camera feed and publishes detected objects
Optimized for NVIDIA Jetson Nano with TensorRT FP16
"""

import rospy
import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
from sensor_msgs.msg import Image
from std_msgs.msg import Header
from cv_bridge import CvBridge, CvBridgeError
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point

# Custom message for detections (you'll need to create this .msg file)
try:
    from autonomous_robot.msg import Detection, DetectionArray
except ImportError:
    rospy.logwarn("Custom Detection messages not found. Using MarkerArray instead.")
    Detection = None
    DetectionArray = None

import time
import os


class YOLODetector:
    """
    Real-time object detection using YOLOv5 optimized with TensorRT
    """
    
    def __init__(self):
        rospy.init_node('yolo_detector', anonymous=False)
        
        # Parameters
        self.model_path = rospy.get_param('~model_path', 
                                         os.path.expanduser('~/catkin_ws/src/autonomous-robot-jetson/models/yolov5s.engine'))
        self.confidence_threshold = rospy.get_param('~confidence_threshold', 0.5)
        self.nms_threshold = rospy.get_param('~nms_threshold', 0.4)
        self.input_size = rospy.get_param('~input_size', 640)
        self.max_detections = rospy.get_param('~max_detections', 100)
        
        # COCO class names (80 classes)
        self.class_names = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
            'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
            'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
            'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
            'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
            'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
            'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
            'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
            'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book',
            'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]
        
        # Colors for visualization (BGR)
        np.random.seed(42)
        self.colors = np.random.randint(0, 255, size=(len(self.class_names), 3), dtype=np.uint8)
        
        # CV Bridge
        self.bridge = CvBridge()
        
        # TensorRT engine
        self.engine = None
        self.context = None
        self.input_binding = None
        self.output_binding = None
        self.stream = None
        
        # CUDA memory buffers
        self.d_input = None
        self.d_output = None
        self.h_input = None
        self.h_output = None
        
        # Load TensorRT engine
        self.load_engine()
        
        # Publishers
        self.detection_pub = rospy.Publisher('/detections', MarkerArray, queue_size=10)
        self.annotated_image_pub = rospy.Publisher('/yolo/annotated_image', Image, queue_size=10)
        
        # Subscriber
        self.image_sub = rospy.Subscriber('/camera/image_raw', Image, self.image_callback, queue_size=1, buff_size=2**24)
        
        # Performance metrics
        self.frame_count = 0
        self.total_time = 0.0
        self.fps = 0.0
        
        rospy.loginfo("YOLOv5 Detector initialized successfully")
        rospy.loginfo(f"Model: {self.model_path}")
        rospy.loginfo(f"Input size: {self.input_size}x{self.input_size}")
        rospy.loginfo(f"Confidence threshold: {self.confidence_threshold}")
        
    def load_engine(self):
        """Load TensorRT engine from file"""
        rospy.loginfo(f"Loading TensorRT engine from {self.model_path}")
        
        if not os.path.exists(self.model_path):
            rospy.logerr(f"Engine file not found: {self.model_path}")
            rospy.signal_shutdown("Engine file not found")
            return
        
        # Create TensorRT logger
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        
        # Load engine
        with open(self.model_path, 'rb') as f:
            runtime = trt.Runtime(TRT_LOGGER)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        if self.engine is None:
            rospy.logerr("Failed to load TensorRT engine")
            rospy.signal_shutdown("Failed to load engine")
            return
        
        # Create execution context
        self.context = self.engine.create_execution_context()
        
        # Get input/output bindings
        self.input_binding = self.engine.get_binding_index('images')
        self.output_binding = self.engine.get_binding_index('output0')
        
        # Get input/output shapes
        input_shape = self.engine.get_binding_shape(self.input_binding)
        output_shape = self.engine.get_binding_shape(self.output_binding)
        
        rospy.loginfo(f"Input shape: {input_shape}")
        rospy.loginfo(f"Output shape: {output_shape}")
        
        # Allocate CUDA memory
        input_size = trt.volume(input_shape) * np.dtype(np.float32).itemsize
        output_size = trt.volume(output_shape) * np.dtype(np.float32).itemsize
        
        self.h_input = cuda.pagelocked_empty(trt.volume(input_shape), dtype=np.float32)
        self.h_output = cuda.pagelocked_empty(trt.volume(output_shape), dtype=np.float32)
        
        self.d_input = cuda.mem_alloc(input_size)
        self.d_output = cuda.mem_alloc(output_size)
        
        # Create CUDA stream
        self.stream = cuda.Stream()
        
        rospy.loginfo("TensorRT engine loaded successfully")
        
    def preprocess_image(self, image):
        """
        Preprocess image for YOLO input
        - Resize to input_size x input_size
        - Normalize to [0, 1]
        - Convert to CHW format
        - Add batch dimension
        """
        # Resize with letterbox (keep aspect ratio)
        h, w = image.shape[:2]
        scale = min(self.input_size / h, self.input_size / w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Create letterbox image
        letterbox = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        top = (self.input_size - new_h) // 2
        left = (self.input_size - new_w) // 2
        letterbox[top:top+new_h, left:left+new_w] = resized
        
        # Normalize and convert to float32
        img = letterbox.astype(np.float32) / 255.0
        
        # HWC to CHW
        img = img.transpose(2, 0, 1)
        
        # Add batch dimension and flatten
        img = np.ascontiguousarray(img)
        
        return img, scale, top, left
        
    def postprocess_detections(self, output, scale, pad_h, pad_w, img_shape):
        """
        Post-process YOLO output
        - Apply confidence threshold
        - Perform NMS
        - Scale boxes back to original image
        """
        # Reshape output
        # YOLOv5 output shape: [1, 25200, 85] for 640x640 input
        # 85 = 4 (bbox) + 1 (conf) + 80 (classes)
        output = output.reshape(-1, 85)
        
        # Filter by confidence
        conf_mask = output[:, 4] > self.confidence_threshold
        output = output[conf_mask]
        
        if len(output) == 0:
            return []
        
        # Get class scores and class ids
        class_scores = output[:, 5:] * output[:, 4:5]
        class_ids = np.argmax(class_scores, axis=1)
        class_confidences = class_scores[np.arange(len(class_ids)), class_ids]
        
        # Convert from center format to corner format
        boxes = output[:, :4].copy()
        boxes[:, 0] = output[:, 0] - output[:, 2] / 2  # x1
        boxes[:, 1] = output[:, 1] - output[:, 3] / 2  # y1
        boxes[:, 2] = output[:, 0] + output[:, 2] / 2  # x2
        boxes[:, 3] = output[:, 1] + output[:, 3] / 2  # y2
        
        # Scale boxes back to original image
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_w) / scale
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_h) / scale
        
        # Clip to image boundaries
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, img_shape[1])
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, img_shape[0])
        
        # NMS
        detections = []
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(),
            class_confidences.tolist(),
            self.confidence_threshold,
            self.nms_threshold
        )
        
        if len(indices) > 0:
            for i in indices.flatten()[:self.max_detections]:
                detections.append({
                    'class_id': int(class_ids[i]),
                    'class_name': self.class_names[int(class_ids[i])],
                    'confidence': float(class_confidences[i]),
                    'bbox': boxes[i].tolist()
                })
        
        return detections
        
    def detect(self, image):
        """Run inference on image"""
        start_time = time.time()
        
        # Preprocess
        img_input, scale, pad_h, pad_w = self.preprocess_image(image)
        
        # Copy to host buffer
        np.copyto(self.h_input, img_input.ravel())
        
        # Transfer to GPU
        cuda.memcpy_htod_async(self.d_input, self.h_input, self.stream)
        
        # Run inference
        self.context.execute_async_v2(
            bindings=[int(self.d_input), int(self.d_output)],
            stream_handle=self.stream.handle
        )
        
        # Transfer predictions back to host
        cuda.memcpy_dtoh_async(self.h_output, self.d_output, self.stream)
        
        # Synchronize
        self.stream.synchronize()
        
        # Post-process
        detections = self.postprocess_detections(
            self.h_output.copy(),
            scale, pad_h, pad_w,
            image.shape[:2]
        )
        
        inference_time = time.time() - start_time
        
        return detections, inference_time
        
    def draw_detections(self, image, detections):
        """Draw bounding boxes and labels on image"""
        annotated = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = map(int, det['bbox'])
            class_id = det['class_id']
            confidence = det['confidence']
            class_name = det['class_name']
            
            # Draw box
            color = tuple(map(int, self.colors[class_id]))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
            cv2.putText(annotated, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return annotated
        
    def create_marker_array(self, detections, header):
        """Create MarkerArray from detections for RViz visualization"""
        marker_array = MarkerArray()
        
        for i, det in enumerate(detections):
            marker = Marker()
            marker.header = header
            marker.ns = "detections"
            marker.id = i
            marker.type = Marker.TEXT_VIEW_FACING
            marker.action = Marker.ADD
            
            # Position (use center of bounding box, convert to robot coordinates)
            x1, y1, x2, y2 = det['bbox']
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            
            marker.pose.position.x = cx / 100.0  # Scale for visualization
            marker.pose.position.y = cy / 100.0
            marker.pose.position.z = 1.0
            
            marker.scale.z = 0.2
            marker.color.r = 1.0
            marker.color.g = 1.0
            marker.color.b = 1.0
            marker.color.a = 1.0
            
            marker.text = f"{det['class_name']}: {det['confidence']:.2f}"
            marker.lifetime = rospy.Duration(0.5)
            
            marker_array.markers.append(marker)
        
        return marker_array
        
    def image_callback(self, msg):
        """Process incoming image messages"""
        try:
            # Convert ROS Image to OpenCV format
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as e:
            rospy.logerr(f"CV Bridge Error: {e}")
            return
        
        # Run detection
        detections, inference_time = self.detect(cv_image)
        
        # Update FPS counter
        self.frame_count += 1
        self.total_time += inference_time
        if self.frame_count % 30 == 0:
            self.fps = 30.0 / self.total_time
            rospy.loginfo(f"FPS: {self.fps:.1f} | Detections: {len(detections)}")
            self.total_time = 0.0
        
        # Publish detections as markers
        if len(detections) > 0:
            marker_array = self.create_marker_array(detections, msg.header)
            self.detection_pub.publish(marker_array)
        
        # Draw and publish annotated image
        annotated = self.draw_detections(cv_image, detections)
        
        # Add FPS counter
        cv2.putText(annotated, f"FPS: {self.fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        try:
            annotated_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            annotated_msg.header = msg.header
            self.annotated_image_pub.publish(annotated_msg)
        except CvBridgeError as e:
            rospy.logerr(f"CV Bridge Error: {e}")
            
    def cleanup(self):
        """Clean up resources"""
        rospy.loginfo("Shutting down YOLOv5 Detector")
        if self.context:
            del self.context
        if self.engine:
            del self.engine
        if self.d_input:
            self.d_input.free()
        if self.d_output:
            self.d_output.free()


def main():
    try:
        detector = YOLODetector()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    finally:
        if 'detector' in locals():
            detector.cleanup()


if __name__ == '__main__':
    main()
