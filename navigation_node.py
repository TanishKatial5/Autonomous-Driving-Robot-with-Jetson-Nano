#!/usr/bin/env python3
"""
Navigation Node with A* Path Planning
Autonomous navigation with dynamic obstacle avoidance
Integrates LiDAR data and object detection for decision making
"""

import rospy
import math
import numpy as np
from geometry_msgs.msg import Twist, PoseStamped, Point
from nav_msgs.msg import Odometry, Path, OccupancyGrid
from std_msgs.msg import Bool, String
from visualization_msgs.msg import Marker, MarkerArray
from tf.transformations import euler_from_quaternion
import heapq
from collections import deque
import threading


class Node:
    """A* pathfinding node"""
    def __init__(self, x, y, g=0, h=0, parent=None):
        self.x = x
        self.y = y
        self.g = g  # Cost from start
        self.h = h  # Heuristic cost to goal
        self.f = g + h  # Total cost
        self.parent = parent
    
    def __lt__(self, other):
        return self.f < other.f
    
    def __eq__(self, other):
        return self.x == other.x and self.y == other.y
    
    def __hash__(self):
        return hash((self.x, self.y))


class NavigationNode:
    """
    Autonomous navigation with A* path planning and dynamic obstacle avoidance
    """
    
    def __init__(self):
        rospy.init_node('navigation_node', anonymous=False)
        
        # Navigation parameters
        self.max_linear_speed = rospy.get_param('~max_linear_speed', 0.5)  # m/s
        self.max_angular_speed = rospy.get_param('~max_angular_speed', 1.0)  # rad/s
        self.goal_tolerance = rospy.get_param('~goal_tolerance', 0.2)  # meters
        self.orientation_tolerance = rospy.get_param('~orientation_tolerance', 0.1)  # radians
        
        # Path planning parameters
        self.replan_interval = rospy.get_param('~replan_interval', 2.0)  # seconds
        self.grid_resolution = rospy.get_param('~grid_resolution', 0.1)  # meters
        
        # Control parameters
        self.lookahead_distance = rospy.get_param('~lookahead_distance', 0.5)  # meters
        self.k_rho = rospy.get_param('~k_rho', 0.8)  # Linear velocity gain
        self.k_alpha = rospy.get_param('~k_alpha', 1.5)  # Angular velocity gain
        self.k_beta = rospy.get_param('~k_beta', -0.5)  # Final orientation gain
        
        # State variables
        self.current_pose = None
        self.current_goal = None
        self.current_path = []
        self.navigation_active = False
        self.emergency_stop = False
        self.local_costmap = None
        
        # Thread safety
        self.lock = threading.Lock()
        
        # Publishers
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        self.path_pub = rospy.Publisher('/planned_path', Path, queue_size=10)
        self.status_pub = rospy.Publisher('/navigation_status', String, queue_size=10)
        self.goal_marker_pub = rospy.Publisher('/goal_marker', Marker, queue_size=10)
        
        # Subscribers
        self.odom_sub = rospy.Subscriber('/odom', Odometry, self.odom_callback, queue_size=1)
        self.goal_sub = rospy.Subscriber('/move_base_simple/goal', PoseStamped, self.goal_callback, queue_size=1)
        self.costmap_sub = rospy.Subscriber('/local_costmap', OccupancyGrid, self.costmap_callback, queue_size=1)
        self.emergency_stop_sub = rospy.Subscriber('/emergency_stop', Bool, self.emergency_stop_callback, queue_size=1)
        
        # Navigation timer
        self.nav_timer = rospy.Timer(rospy.Duration(0.1), self.navigation_loop)  # 10 Hz
        self.replan_timer = None
        
        rospy.loginfo("Navigation Node initialized")
        rospy.loginfo(f"Max speeds: Linear={self.max_linear_speed}m/s, Angular={self.max_angular_speed}rad/s")
        rospy.loginfo(f"Goal tolerance: {self.goal_tolerance}m")
        
    def odom_callback(self, msg):
        """Update current pose from odometry"""
        with self.lock:
            self.current_pose = {
                'x': msg.pose.pose.position.x,
                'y': msg.pose.pose.position.y,
                'theta': self.get_yaw_from_quaternion(msg.pose.pose.orientation)
            }
    
    def goal_callback(self, msg):
        """Receive new navigation goal"""
        goal_x = msg.pose.position.x
        goal_y = msg.pose.position.y
        goal_theta = self.get_yaw_from_quaternion(msg.pose.orientation)
        
        with self.lock:
            self.current_goal = {
                'x': goal_x,
                'y': goal_y,
                'theta': goal_theta
            }
            self.navigation_active = True
        
        rospy.loginfo(f"New goal received: ({goal_x:.2f}, {goal_y:.2f})")
        self.status_pub.publish(String("Goal received, planning path..."))
        
        # Publish goal marker
        self.publish_goal_marker(goal_x, goal_y)
        
        # Plan initial path
        self.plan_path()
        
        # Start replanning timer
        if self.replan_timer:
            self.replan_timer.shutdown()
        self.replan_timer = rospy.Timer(rospy.Duration(self.replan_interval), self.replan_callback)
    
    def costmap_callback(self, msg):
        """Update local costmap"""
        with self.lock:
            self.local_costmap = msg
    
    def emergency_stop_callback(self, msg):
        """Handle emergency stop"""
        with self.lock:
            self.emergency_stop = msg.data
        
        if msg.data:
            rospy.logwarn("EMERGENCY STOP activated!")
            self.status_pub.publish(String("Emergency stop - obstacle too close"))
            self.stop_robot()
    
    def get_yaw_from_quaternion(self, quaternion):
        """Extract yaw angle from quaternion"""
        orientation_list = [quaternion.x, quaternion.y, quaternion.z, quaternion.w]
        _, _, yaw = euler_from_quaternion(orientation_list)
        return yaw
    
    def heuristic(self, x1, y1, x2, y2):
        """Euclidean distance heuristic for A*"""
        return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    
    def is_valid_cell(self, x, y, costmap):
        """Check if cell is valid and free"""
        if costmap is None:
            return True
        
        width = costmap.info.width
        height = costmap.info.height
        
        if x < 0 or x >= width or y < 0 or y >= height:
            return False
        
        # Check if cell is occupied
        index = y * width + x
        if index >= len(costmap.data):
            return False
        
        cost = costmap.data[index]
        
        # -1 = unknown, 0 = free, 1-99 = low cost, 100 = occupied
        return cost >= 0 and cost < 80  # Allow traversal up to 80% cost
    
    def world_to_grid(self, x, y, costmap):
        """Convert world coordinates to grid coordinates"""
        if costmap is None:
            return None, None
        
        origin_x = costmap.info.origin.position.x
        origin_y = costmap.info.origin.position.y
        resolution = costmap.info.resolution
        
        grid_x = int((x - origin_x) / resolution)
        grid_y = int((y - origin_y) / resolution)
        
        return grid_x, grid_y
    
    def grid_to_world(self, grid_x, grid_y, costmap):
        """Convert grid coordinates to world coordinates"""
        if costmap is None:
            return None, None
        
        origin_x = costmap.info.origin.position.x
        origin_y = costmap.info.origin.position.y
        resolution = costmap.info.resolution
        
        x = origin_x + (grid_x + 0.5) * resolution
        y = origin_y + (grid_y + 0.5) * resolution
        
        return x, y
    
    def a_star_planning(self, start_x, start_y, goal_x, goal_y, costmap):
        """A* path planning algorithm"""
        if costmap is None:
            rospy.logwarn("No costmap available, cannot plan path")
            return []
        
        # Convert to grid coordinates
        start_grid_x, start_grid_y = self.world_to_grid(start_x, start_y, costmap)
        goal_grid_x, goal_grid_y = self.world_to_grid(goal_x, goal_y, costmap)
        
        if start_grid_x is None or goal_grid_x is None:
            rospy.logwarn("Invalid start or goal position")
            return []
        
        # Check if start and goal are valid
        if not self.is_valid_cell(start_grid_x, start_grid_y, costmap):
            rospy.logwarn("Start position is occupied")
            return []
        
        if not self.is_valid_cell(goal_grid_x, goal_grid_y, costmap):
            rospy.logwarn("Goal position is occupied")
            return []
        
        # A* algorithm
        start_node = Node(start_grid_x, start_grid_y, 0, 
                         self.heuristic(start_grid_x, start_grid_y, goal_grid_x, goal_grid_y))
        goal_node = Node(goal_grid_x, goal_grid_y)
        
        open_set = []
        heapq.heappush(open_set, start_node)
        closed_set = set()
        
        # 8-connected grid
        directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), 
                     (0, 1), (1, -1), (1, 0), (1, 1)]
        
        max_iterations = 10000
        iterations = 0
        
        while open_set and iterations < max_iterations:
            iterations += 1
            current = heapq.heappop(open_set)
            
            # Check if goal reached
            if current == goal_node:
                # Reconstruct path
                path = []
                while current:
                    x, y = self.grid_to_world(current.x, current.y, costmap)
                    path.append((x, y))
                    current = current.parent
                path.reverse()
                rospy.loginfo(f"Path found with {len(path)} waypoints")
                return path
            
            closed_set.add(current)
            
            # Explore neighbors
            for dx, dy in directions:
                neighbor_x = current.x + dx
                neighbor_y = current.y + dy
                
                if not self.is_valid_cell(neighbor_x, neighbor_y, costmap):
                    continue
                
                neighbor = Node(neighbor_x, neighbor_y)
                
                if neighbor in closed_set:
                    continue
                
                # Calculate cost
                move_cost = math.sqrt(dx*dx + dy*dy)  # Diagonal = 1.414, straight = 1
                g = current.g + move_cost
                h = self.heuristic(neighbor_x, neighbor_y, goal_grid_x, goal_grid_y)
                
                neighbor.g = g
                neighbor.h = h
                neighbor.f = g + h
                neighbor.parent = current
                
                # Check if neighbor already in open set with lower cost
                in_open = False
                for node in open_set:
                    if node == neighbor and node.g <= neighbor.g:
                        in_open = True
                        break
                
                if not in_open:
                    heapq.heappush(open_set, neighbor)
        
        rospy.logwarn("No path found to goal")
        return []
    
    def plan_path(self):
        """Plan path from current position to goal"""
        with self.lock:
            if not self.current_pose or not self.current_goal:
                return
            
            start_x = self.current_pose['x']
            start_y = self.current_pose['y']
            goal_x = self.current_goal['x']
            goal_y = self.current_goal['y']
            costmap = self.local_costmap
        
        # Plan path using A*
        path = self.a_star_planning(start_x, start_y, goal_x, goal_y, costmap)
        
        with self.lock:
            self.current_path = path
        
        # Publish path for visualization
        self.publish_path(path)
    
    def replan_callback(self, event):
        """Periodic replanning"""
        if self.navigation_active:
            rospy.loginfo("Replanning path...")
            self.plan_path()
    
    def publish_path(self, path):
        """Publish path for RViz visualization"""
        path_msg = Path()
        path_msg.header.stamp = rospy.Time.now()
        path_msg.header.frame_id = "odom"
        
        for x, y in path:
            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = 0.0
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)
        
        self.path_pub.publish(path_msg)
    
    def publish_goal_marker(self, x, y):
        """Publish goal marker for visualization"""
        marker = Marker()
        marker.header.frame_id = "odom"
        marker.header.stamp = rospy.Time.now()
        marker.ns = "goal"
        marker.id = 0
        marker.type = Marker.ARROW
        marker.action = Marker.ADD
        
        marker.pose.position.x = x
        marker.pose.position.y = y
        marker.pose.position.z = 0.0
        marker.pose.orientation.w = 1.0
        
        marker.scale.x = 0.5
        marker.scale.y = 0.1
        marker.scale.z = 0.1
        
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 1.0
        
        self.goal_marker_pub.publish(marker)
    
    def get_lookahead_point(self, path, current_x, current_y):
        """Get lookahead point on path"""
        if not path:
            return None
        
        # Find closest point on path
        min_dist = float('inf')
        closest_idx = 0
        
        for i, (px, py) in enumerate(path):
            dist = math.sqrt((px - current_x)**2 + (py - current_y)**2)
            if dist < min_dist:
                min_dist = dist
                closest_idx = i
        
        # Find lookahead point
        for i in range(closest_idx, len(path)):
            px, py = path[i]
            dist = math.sqrt((px - current_x)**2 + (py - current_y)**2)
            if dist >= self.lookahead_distance:
                return px, py
        
        # Return last point if no lookahead point found
        return path[-1] if path else None
    
    def calculate_control(self, current_x, current_y, current_theta, target_x, target_y, goal_theta=None):
        """Calculate velocity commands using control law"""
        # Calculate errors in robot frame
        dx = target_x - current_x
        dy = target_y - current_y
        
        # Distance to target
        rho = math.sqrt(dx*dx + dy*dy)
        
        # Angle to target
        alpha = math.atan2(dy, dx) - current_theta
        alpha = math.atan2(math.sin(alpha), math.cos(alpha))  # Normalize to [-pi, pi]
        
        # Calculate velocities
        linear_vel = self.k_rho * rho
        angular_vel = self.k_alpha * alpha
        
        # If goal orientation is specified and we're close to target
        if goal_theta is not None and rho < self.goal_tolerance:
            beta = goal_theta - current_theta
            beta = math.atan2(math.sin(beta), math.cos(beta))
            angular_vel = self.k_beta * beta
        
        # Clamp velocities
        linear_vel = max(-self.max_linear_speed, min(self.max_linear_speed, linear_vel))
        angular_vel = max(-self.max_angular_speed, min(self.max_angular_speed, angular_vel))
        
        return linear_vel, angular_vel
    
    def navigation_loop(self, event):
        """Main navigation control loop"""
        with self.lock:
            if not self.navigation_active or not self.current_pose or not self.current_goal:
                return
            
            if self.emergency_stop:
                self.stop_robot()
                return
            
            current_x = self.current_pose['x']
            current_y = self.current_pose['y']
            current_theta = self.current_pose['theta']
            
            goal_x = self.current_goal['x']
            goal_y = self.current_goal['y']
            goal_theta = self.current_goal['theta']
            
            path = self.current_path
        
        # Check if goal reached
        dist_to_goal = math.sqrt((goal_x - current_x)**2 + (goal_y - current_y)**2)
        
        if dist_to_goal < self.goal_tolerance:
            # Check orientation
            angle_error = abs(goal_theta - current_theta)
            angle_error = min(angle_error, 2*math.pi - angle_error)
            
            if angle_error < self.orientation_tolerance:
                rospy.loginfo("Goal reached!")
                self.status_pub.publish(String("Goal reached"))
                self.stop_robot()
                with self.lock:
                    self.navigation_active = False
                if self.replan_timer:
                    self.replan_timer.shutdown()
                return
            else:
                # Rotate to goal orientation
                _, angular_vel = self.calculate_control(
                    current_x, current_y, current_theta,
                    goal_x, goal_y, goal_theta
                )
                self.send_velocity(0.0, angular_vel)
                return
        
        # Follow path
        if path:
            lookahead = self.get_lookahead_point(path, current_x, current_y)
            if lookahead:
                target_x, target_y = lookahead
                linear_vel, angular_vel = self.calculate_control(
                    current_x, current_y, current_theta,
                    target_x, target_y
                )
                self.send_velocity(linear_vel, angular_vel)
            else:
                rospy.logwarn("No lookahead point found")
                self.stop_robot()
        else:
            rospy.logwarn("No path available")
            self.stop_robot()
    
    def send_velocity(self, linear, angular):
        """Send velocity command to robot"""
        cmd = Twist()
        cmd.linear.x = linear
        cmd.angular.z = angular
        self.cmd_vel_pub.publish(cmd)
    
    def stop_robot(self):
        """Stop the robot"""
        self.send_velocity(0.0, 0.0)


def main():
    try:
        nav_node = NavigationNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass


if __name__ == '__main__':
    main()
