#!/usr/bin/env python3
"""
LiDAR Processor Node
Processes LiDAR data for obstacle detection and avoidance
Converts raw LiDAR scans to obstacle information for navigation
Implements safety zones and emergency stop logic
"""

import rospy
import math
import numpy as np
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist, Point
from std_msgs.msg import Bool, Float32
from visualization_msgs.msg import Marker, MarkerArray
from nav_msgs.msg import OccupancyGrid, GridCells
import threading


class LidarProcessor:
    """
    Process LiDAR data for obstacle detection and collision avoidance
    Supports RPLidar A1/A2 and similar 360-degree LiDAR sensors
    """
    
    def __init__(self):
        rospy.init_node('lidar_processor', anonymous=False)
        
        # Parameters
        self.safety_distance = rospy.get_param('~safety_distance', 0.5)  # meters
        self.warning_distance = rospy.get_param('~warning_distance', 0.8)  # meters
        self.critical_distance = rospy.get_param('~critical_distance', 0.3)  # meters
        
        # Angular sectors for obstacle detection (in degrees)
        self.front_angle = rospy.get_param('~front_angle', 30)  # ±30° for front
        self.side_angle = rospy.get_param('~side_angle', 60)  # ±60° for sides
        
        # Grid map parameters
        self.map_resolution = rospy.get_param('~map_resolution', 0.05)  # meters per cell
        self.map_width = rospy.get_param('~map_width', 100)  # cells
        self.map_height = rospy.get_param('~map_height', 100)  # cells
        
        # Filtering parameters
        self.min_range = rospy.get_param('~min_range', 0.15)  # meters
        self.max_range = rospy.get_param('~max_range', 12.0)  # meters
        self.median_filter_size = rospy.get_param('~median_filter_size', 5)
        
        # State variables
        self.current_scan = None
        self.obstacle_detected = False
        self.emergency_stop = False
        self.closest_obstacle_distance = float('inf')
        self.closest_obstacle_angle = 0.0
        
        # Sector obstacles (front, left, right, back)
        self.sector_obstacles = {
            'front': float('inf'),
            'front_left': float('inf'),
            'front_right': float('inf'),
            'left': float('inf'),
            'right': float('inf'),
            'back': float('inf')
        }
        
        # Thread safety
        self.lock = threading.Lock()
        
        # Publishers
        self.obstacle_pub = rospy.Publisher('/obstacle_detected', Bool, queue_size=10)
        self.emergency_stop_pub = rospy.Publisher('/emergency_stop', Bool, queue_size=10)
        self.closest_obstacle_pub = rospy.Publisher('/closest_obstacle_distance', Float32, queue_size=10)
        self.filtered_scan_pub = rospy.Publisher('/scan_filtered', LaserScan, queue_size=10)
        self.obstacle_marker_pub = rospy.Publisher('/obstacle_markers', MarkerArray, queue_size=10)
        self.costmap_pub = rospy.Publisher('/local_costmap', OccupancyGrid, queue_size=10)
        
        # Subscriber
        self.scan_sub = rospy.Subscriber('/scan', LaserScan, self.scan_callback, queue_size=1)
        
        rospy.loginfo("LiDAR Processor initialized")
        rospy.loginfo(f"Safety distance: {self.safety_distance}m")
        rospy.loginfo(f"Warning distance: {self.warning_distance}m")
        rospy.loginfo(f"Critical distance: {self.critical_distance}m")
        
    def median_filter(self, data, kernel_size=5):
        """Apply median filter to remove noise"""
        if len(data) < kernel_size:
            return data
        
        filtered = []
        half_kernel = kernel_size // 2
        
        for i in range(len(data)):
            # Get window
            start = max(0, i - half_kernel)
            end = min(len(data), i + half_kernel + 1)
            window = data[start:end]
            
            # Filter out invalid values
            valid_values = [v for v in window if not math.isinf(v) and not math.isnan(v)]
            
            if valid_values:
                filtered.append(np.median(valid_values))
            else:
                filtered.append(float('inf'))
        
        return filtered
        
    def filter_scan(self, scan):
        """Filter and clean LiDAR scan data"""
        ranges = list(scan.ranges)
        
        # Replace invalid values
        for i in range(len(ranges)):
            if math.isnan(ranges[i]) or math.isinf(ranges[i]):
                ranges[i] = scan.range_max
            elif ranges[i] < self.min_range:
                ranges[i] = scan.range_max
            elif ranges[i] > self.max_range:
                ranges[i] = scan.range_max
        
        # Apply median filter
        ranges = self.median_filter(ranges, self.median_filter_size)
        
        return ranges
        
    def analyze_sectors(self, scan, filtered_ranges):
        """Analyze obstacles in different sectors around the robot"""
        angle_min = scan.angle_min
        angle_increment = scan.angle_increment
        
        # Reset sector obstacles
        for key in self.sector_obstacles:
            self.sector_obstacles[key] = float('inf')
        
        # Analyze each range reading
        for i, distance in enumerate(filtered_ranges):
            if math.isinf(distance) or distance > self.max_range:
                continue
            
            # Calculate angle in degrees
            angle_rad = angle_min + i * angle_increment
            angle_deg = math.degrees(angle_rad)
            
            # Normalize angle to [-180, 180]
            angle_deg = ((angle_deg + 180) % 360) - 180
            
            # Determine sector
            if -self.front_angle <= angle_deg <= self.front_angle:
                self.sector_obstacles['front'] = min(self.sector_obstacles['front'], distance)
            elif -self.side_angle <= angle_deg < -self.front_angle:
                self.sector_obstacles['front_right'] = min(self.sector_obstacles['front_right'], distance)
            elif self.front_angle < angle_deg <= self.side_angle:
                self.sector_obstacles['front_left'] = min(self.sector_obstacles['front_left'], distance)
            elif -180 <= angle_deg < -self.side_angle:
                self.sector_obstacles['right'] = min(self.sector_obstacles['right'], distance)
            elif self.side_angle < angle_deg <= 180:
                self.sector_obstacles['left'] = min(self.sector_obstacles['left'], distance)
        
        # Find closest obstacle overall
        min_distance = float('inf')
        min_angle = 0.0
        
        for i, distance in enumerate(filtered_ranges):
            if distance < min_distance and distance > self.min_range:
                min_distance = distance
                min_angle = angle_min + i * angle_increment
        
        return min_distance, min_angle
        
    def check_safety(self, min_distance):
        """Check if robot is in safe, warning, or critical zone"""
        emergency_stop = False
        obstacle_detected = False
        
        if min_distance < self.critical_distance:
            emergency_stop = True
            obstacle_detected = True
            rospy.logwarn_throttle(1.0, f"CRITICAL: Obstacle at {min_distance:.2f}m - EMERGENCY STOP!")
        elif min_distance < self.safety_distance:
            obstacle_detected = True
            rospy.loginfo_throttle(2.0, f"WARNING: Obstacle at {min_distance:.2f}m")
        elif min_distance < self.warning_distance:
            rospy.loginfo_throttle(5.0, f"Obstacle detected at {min_distance:.2f}m")
        
        return emergency_stop, obstacle_detected
        
    def create_obstacle_markers(self, scan, filtered_ranges):
        """Create visualization markers for obstacles"""
        marker_array = MarkerArray()
        
        # Clear previous markers
        delete_marker = Marker()
        delete_marker.action = Marker.DELETEALL
        marker_array.markers.append(delete_marker)
        
        angle_min = scan.angle_min
        angle_increment = scan.angle_increment
        
        marker_id = 0
        for i, distance in enumerate(filtered_ranges):
            if math.isinf(distance) or distance > self.max_range:
                continue
            
            # Only show obstacles within warning distance
            if distance > self.warning_distance:
                continue
            
            angle = angle_min + i * angle_increment
            
            # Convert polar to Cartesian
            x = distance * math.cos(angle)
            y = distance * math.sin(angle)
            
            # Create marker
            marker = Marker()
            marker.header.frame_id = "base_link"
            marker.header.stamp = scan.header.stamp
            marker.ns = "obstacles"
            marker.id = marker_id
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            
            marker.pose.position.x = x
            marker.pose.position.y = y
            marker.pose.position.z = 0.0
            marker.pose.orientation.w = 1.0
            
            marker.scale.x = 0.1
            marker.scale.y = 0.1
            marker.scale.z = 0.1
            
            # Color based on distance
            if distance < self.critical_distance:
                marker.color.r = 1.0
                marker.color.g = 0.0
                marker.color.b = 0.0
            elif distance < self.safety_distance:
                marker.color.r = 1.0
                marker.color.g = 0.5
                marker.color.b = 0.0
            else:
                marker.color.r = 1.0
                marker.color.g = 1.0
                marker.color.b = 0.0
            
            marker.color.a = 0.8
            marker.lifetime = rospy.Duration(0.5)
            
            marker_array.markers.append(marker)
            marker_id += 1
        
        return marker_array
        
    def create_local_costmap(self, scan, filtered_ranges):
        """Create a local costmap from LiDAR data"""
        # Initialize costmap
        costmap = OccupancyGrid()
        costmap.header.frame_id = "base_link"
        costmap.header.stamp = scan.header.stamp
        
        costmap.info.resolution = self.map_resolution
        costmap.info.width = self.map_width
        costmap.info.height = self.map_height
        
        # Robot at center of map
        costmap.info.origin.position.x = -self.map_width * self.map_resolution / 2.0
        costmap.info.origin.position.y = -self.map_height * self.map_resolution / 2.0
        costmap.info.origin.orientation.w = 1.0
        
        # Initialize grid with unknown (-1)
        grid = np.full((self.map_height, self.map_width), -1, dtype=np.int8)
        
        angle_min = scan.angle_min
        angle_increment = scan.angle_increment
        
        # Mark obstacles in grid
        for i, distance in enumerate(filtered_ranges):
            if math.isinf(distance) or distance > self.max_range:
                continue
            
            angle = angle_min + i * angle_increment
            
            # Convert to grid coordinates
            x = distance * math.cos(angle)
            y = distance * math.sin(angle)
            
            grid_x = int((x - costmap.info.origin.position.x) / self.map_resolution)
            grid_y = int((y - costmap.info.origin.position.y) / self.map_resolution)
            
            if 0 <= grid_x < self.map_width and 0 <= grid_y < self.map_height:
                # Mark cell as occupied (100)
                grid[grid_y, grid_x] = 100
                
                # Inflate obstacles (make them appear larger for safety)
                inflation_radius = int(self.safety_distance / self.map_resolution)
                for dy in range(-inflation_radius, inflation_radius + 1):
                    for dx in range(-inflation_radius, inflation_radius + 1):
                        nx, ny = grid_x + dx, grid_y + dy
                        if 0 <= nx < self.map_width and 0 <= ny < self.map_height:
                            # Distance-based cost
                            dist = math.sqrt(dx*dx + dy*dy) * self.map_resolution
                            if dist < self.safety_distance:
                                cost = int(100 * (1.0 - dist / self.safety_distance))
                                grid[ny, nx] = max(grid[ny, nx], cost)
        
        # Mark free space along rays
        for i, distance in enumerate(filtered_ranges):
            angle = angle_min + i * angle_increment
            
            max_dist = min(distance, self.max_range)
            steps = int(max_dist / self.map_resolution)
            
            for step in range(steps):
                r = step * self.map_resolution
                x = r * math.cos(angle)
                y = r * math.sin(angle)
                
                grid_x = int((x - costmap.info.origin.position.x) / self.map_resolution)
                grid_y = int((y - costmap.info.origin.position.y) / self.map_resolution)
                
                if 0 <= grid_x < self.map_width and 0 <= grid_y < self.map_height:
                    if grid[grid_y, grid_x] == -1:  # Only mark if unknown
                        grid[grid_y, grid_x] = 0  # Free space
        
        # Flatten and convert to list
        costmap.data = grid.flatten().tolist()
        
        return costmap
        
    def scan_callback(self, scan):
        """Process incoming LiDAR scan"""
        with self.lock:
            self.current_scan = scan
        
        # Filter scan data
        filtered_ranges = self.filter_scan(scan)
        
        # Analyze sectors
        min_distance, min_angle = self.analyze_sectors(scan, filtered_ranges)
        
        # Update state
        with self.lock:
            self.closest_obstacle_distance = min_distance
            self.closest_obstacle_angle = min_angle
        
        # Check safety
        emergency_stop, obstacle_detected = self.check_safety(min_distance)
        
        with self.lock:
            self.emergency_stop = emergency_stop
            self.obstacle_detected = obstacle_detected
        
        # Publish safety status
        self.obstacle_pub.publish(Bool(obstacle_detected))
        self.emergency_stop_pub.publish(Bool(emergency_stop))
        self.closest_obstacle_pub.publish(Float32(min_distance))
        
        # Publish filtered scan
        filtered_scan = LaserScan()
        filtered_scan.header = scan.header
        filtered_scan.angle_min = scan.angle_min
        filtered_scan.angle_max = scan.angle_max
        filtered_scan.angle_increment = scan.angle_increment
        filtered_scan.time_increment = scan.time_increment
        filtered_scan.scan_time = scan.scan_time
        filtered_scan.range_min = scan.range_min
        filtered_scan.range_max = scan.range_max
        filtered_scan.ranges = filtered_ranges
        self.filtered_scan_pub.publish(filtered_scan)
        
        # Create and publish obstacle markers
        marker_array = self.create_obstacle_markers(scan, filtered_ranges)
        self.obstacle_marker_pub.publish(marker_array)
        
        # Create and publish local costmap
        costmap = self.create_local_costmap(scan, filtered_ranges)
        self.costmap_pub.publish(costmap)
        
        # Log sector information periodically
        if rospy.Time.now().to_sec() % 5 < 0.1:  # Every 5 seconds
            rospy.loginfo("Sector distances:")
            for sector, dist in self.sector_obstacles.items():
                if dist < float('inf'):
                    rospy.loginfo(f"  {sector}: {dist:.2f}m")
                    
    def get_obstacle_info(self):
        """Get current obstacle information (for use by other nodes)"""
        with self.lock:
            return {
                'obstacle_detected': self.obstacle_detected,
                'emergency_stop': self.emergency_stop,
                'closest_distance': self.closest_obstacle_distance,
                'closest_angle': self.closest_obstacle_angle,
                'sectors': self.sector_obstacles.copy()
            }


def main():
    try:
        processor = LidarProcessor()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass


if __name__ == '__main__':
    main()
