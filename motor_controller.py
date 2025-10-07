#!/usr/bin/env python3
"""
Motor Controller Node with PID Control
Controls DC motors with encoder feedback for precise movement
Supports differential drive robots (2-wheel or 4-wheel)
"""

import rospy
import RPi.GPIO as GPIO
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32, Int32
from tf.transformations import quaternion_from_euler
import tf2_ros
import geometry_msgs.msg
import math
import threading
import time


class PIDController:
    """Simple PID controller for motor speed regulation"""
    
    def __init__(self, kp, ki, kd, output_min=-100, output_max=100):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_min = output_min
        self.output_max = output_max
        
        self.prev_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()
        
    def compute(self, setpoint, measured_value):
        """Compute PID output"""
        current_time = time.time()
        dt = current_time - self.last_time
        
        if dt <= 0.0:
            dt = 0.001
        
        # Calculate error
        error = setpoint - measured_value
        
        # Proportional term
        p_term = self.kp * error
        
        # Integral term
        self.integral += error * dt
        i_term = self.ki * self.integral
        
        # Derivative term
        derivative = (error - self.prev_error) / dt
        d_term = self.kd * derivative
        
        # Calculate output
        output = p_term + i_term + d_term
        
        # Clamp output
        output = max(self.output_min, min(self.output_max, output))
        
        # Save values for next iteration
        self.prev_error = error
        self.last_time = current_time
        
        return output
    
    def reset(self):
        """Reset PID controller"""
        self.prev_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()


class MotorController:
    """
    Motor controller for differential drive robot
    Handles motor PWM, encoder reading, and velocity control with PID
    """
    
    def __init__(self):
        rospy.init_node('motor_controller', anonymous=False)
        
        # Robot parameters
        self.wheel_base = rospy.get_param('~wheel_base', 0.20)  # meters
        self.wheel_radius = rospy.get_param('~wheel_radius', 0.033)  # meters
        self.encoder_cpr = rospy.get_param('~encoder_cpr', 360)  # counts per revolution
        self.max_rpm = rospy.get_param('~max_rpm', 100)
        
        # GPIO pins for motors (L298N driver)
        # Left motor
        self.left_pwm_pin = rospy.get_param('~left_pwm_pin', 12)
        self.left_in1_pin = rospy.get_param('~left_in1_pin', 23)
        self.left_in2_pin = rospy.get_param('~left_in2_pin', 24)
        self.left_encoder_a = rospy.get_param('~left_encoder_a', 17)
        self.left_encoder_b = rospy.get_param('~left_encoder_b', 27)
        
        # Right motor
        self.right_pwm_pin = rospy.get_param('~right_pwm_pin', 13)
        self.right_in1_pin = rospy.get_param('~right_in1_pin', 5)
        self.right_in2_pin = rospy.get_param('~right_in2_pin', 6)
        self.right_encoder_a = rospy.get_param('~right_encoder_a', 22)
        self.right_encoder_b = rospy.get_param('~right_encoder_b', 10)
        
        # PID parameters
        kp = rospy.get_param('~pid_kp', 1.5)
        ki = rospy.get_param('~pid_ki', 0.5)
        kd = rospy.get_param('~pid_kd', 0.1)
        
        # Control loop rate
        self.control_rate = rospy.get_param('~control_rate', 50)  # Hz
        
        # Initialize GPIO
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        self.setup_gpio()
        
        # PID controllers for each motor
        self.left_pid = PIDController(kp, ki, kd)
        self.right_pid = PIDController(kp, ki, kd)
        
        # Motor state
        self.left_target_rpm = 0.0
        self.right_target_rpm = 0.0
        self.left_current_rpm = 0.0
        self.right_current_rpm = 0.0
        
        # Encoder counts
        self.left_encoder_count = 0
        self.right_encoder_count = 0
        self.left_encoder_prev = 0
        self.right_encoder_prev = 0
        
        # Odometry
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0
        self.last_odom_time = rospy.Time.now()
        
        # Thread locks
        self.lock = threading.Lock()
        
        # ROS publishers
        self.odom_pub = rospy.Publisher('/odom', Odometry, queue_size=10)
        self.left_rpm_pub = rospy.Publisher('/motor/left_rpm', Float32, queue_size=10)
        self.right_rpm_pub = rospy.Publisher('/motor/right_rpm', Float32, queue_size=10)
        
        # ROS subscriber
        self.cmd_vel_sub = rospy.Subscriber('/cmd_vel', Twist, self.cmd_vel_callback, queue_size=1)
        
        # TF broadcaster
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()
        
        # Start control loop
        self.control_thread = threading.Thread(target=self.control_loop)
        self.control_thread.daemon = True
        self.control_thread.start()
        
        # Start encoder reading thread
        self.encoder_thread = threading.Thread(target=self.encoder_loop)
        self.encoder_thread.daemon = True
        self.encoder_thread.start()
        
        rospy.loginfo("Motor Controller initialized")
        rospy.loginfo(f"Wheel base: {self.wheel_base}m, Wheel radius: {self.wheel_radius}m")
        rospy.loginfo(f"PID gains: Kp={kp}, Ki={ki}, Kd={kd}")
        rospy.loginfo(f"Control rate: {self.control_rate} Hz")
        
        # Safety timer - stop motors if no commands received
        self.last_cmd_time = rospy.Time.now()
        self.cmd_timeout = rospy.Duration(1.0)  # 1 second timeout
        
    def setup_gpio(self):
        """Initialize GPIO pins for motors and encoders"""
        # Setup motor control pins
        GPIO.setup(self.left_pwm_pin, GPIO.OUT)
        GPIO.setup(self.left_in1_pin, GPIO.OUT)
        GPIO.setup(self.left_in2_pin, GPIO.OUT)
        GPIO.setup(self.right_pwm_pin, GPIO.OUT)
        GPIO.setup(self.right_in1_pin, GPIO.OUT)
        GPIO.setup(self.right_in2_pin, GPIO.OUT)
        
        # Setup PWM
        self.left_pwm = GPIO.PWM(self.left_pwm_pin, 1000)  # 1kHz
        self.right_pwm = GPIO.PWM(self.right_pwm_pin, 1000)
        self.left_pwm.start(0)
        self.right_pwm.start(0)
        
        # Setup encoder pins
        GPIO.setup(self.left_encoder_a, GPIO.IN, pull_up_down=GPIO.PUD_UP)
        GPIO.setup(self.left_encoder_b, GPIO.IN, pull_up_down=GPIO.PUD_UP)
        GPIO.setup(self.right_encoder_a, GPIO.IN, pull_up_down=GPIO.PUD_UP)
        GPIO.setup(self.right_encoder_b, GPIO.IN, pull_up_down=GPIO.PUD_UP)
        
        # Setup encoder interrupts
        GPIO.add_event_detect(self.left_encoder_a, GPIO.BOTH, 
                            callback=self.left_encoder_callback)
        GPIO.add_event_detect(self.right_encoder_a, GPIO.BOTH, 
                            callback=self.right_encoder_callback)
        
    def left_encoder_callback(self, channel):
        """Left encoder interrupt handler"""
        with self.lock:
            a_state = GPIO.input(self.left_encoder_a)
            b_state = GPIO.input(self.left_encoder_b)
            
            if a_state == b_state:
                self.left_encoder_count += 1
            else:
                self.left_encoder_count -= 1
                
    def right_encoder_callback(self, channel):
        """Right encoder interrupt handler"""
        with self.lock:
            a_state = GPIO.input(self.right_encoder_a)
            b_state = GPIO.input(self.right_encoder_b)
            
            if a_state == b_state:
                self.right_encoder_count += 1
            else:
                self.right_encoder_count -= 1
                
    def set_motor_speed(self, motor, speed):
        """
        Set motor speed
        motor: 'left' or 'right'
        speed: -100 to 100 (negative = reverse)
        """
        if motor == 'left':
            pwm = self.left_pwm
            in1 = self.left_in1_pin
            in2 = self.left_in2_pin
        else:
            pwm = self.right_pwm
            in1 = self.right_in1_pin
            in2 = self.right_in2_pin
        
        # Clamp speed
        speed = max(-100, min(100, speed))
        
        # Set direction
        if speed > 0:
            GPIO.output(in1, GPIO.HIGH)
            GPIO.output(in2, GPIO.LOW)
        elif speed < 0:
            GPIO.output(in1, GPIO.LOW)
            GPIO.output(in2, GPIO.HIGH)
        else:
            GPIO.output(in1, GPIO.LOW)
            GPIO.output(in2, GPIO.LOW)
        
        # Set PWM duty cycle
        pwm.ChangeDutyCycle(abs(speed))
        
    def cmd_vel_callback(self, msg):
        """Convert Twist message to wheel velocities"""
        linear_vel = msg.linear.x  # m/s
        angular_vel = msg.angular.z  # rad/s
        
        # Convert to wheel velocities using differential drive kinematics
        # v_left = v - (w * L) / 2
        # v_right = v + (w * L) / 2
        left_vel = linear_vel - (angular_vel * self.wheel_base) / 2.0
        right_vel = linear_vel + (angular_vel * self.wheel_base) / 2.0
        
        # Convert m/s to RPM
        # RPM = (velocity / circumference) * 60
        circumference = 2 * math.pi * self.wheel_radius
        left_rpm = (left_vel / circumference) * 60.0
        right_rpm = (right_vel / circumference) * 60.0
        
        # Clamp to max RPM
        left_rpm = max(-self.max_rpm, min(self.max_rpm, left_rpm))
        right_rpm = max(-self.max_rpm, min(self.max_rpm, right_rpm))
        
        with self.lock:
            self.left_target_rpm = left_rpm
            self.right_target_rpm = right_rpm
            self.last_cmd_time = rospy.Time.now()
        
    def encoder_loop(self):
        """Calculate RPM from encoder counts"""
        rate = rospy.Rate(20)  # 20 Hz for RPM calculation
        
        while not rospy.is_shutdown():
            with self.lock:
                # Calculate delta counts
                left_delta = self.left_encoder_count - self.left_encoder_prev
                right_delta = self.right_encoder_count - self.right_encoder_prev
                
                self.left_encoder_prev = self.left_encoder_count
                self.right_encoder_prev = self.right_encoder_count
            
            # Calculate RPM
            # RPM = (counts / CPR) * (60 / dt)
            dt = 1.0 / 20.0  # 20 Hz
            self.left_current_rpm = (left_delta / self.encoder_cpr) * (60.0 / dt)
            self.right_current_rpm = (right_delta / self.encoder_cpr) * (60.0 / dt)
            
            # Publish RPM
            self.left_rpm_pub.publish(Float32(self.left_current_rpm))
            self.right_rpm_pub.publish(Float32(self.right_current_rpm))
            
            # Calculate odometry
            self.update_odometry(left_delta, right_delta, dt)
            
            rate.sleep()
            
    def control_loop(self):
        """Main control loop with PID"""
        rate = rospy.Rate(self.control_rate)
        
        while not rospy.is_shutdown():
            # Safety check - stop if no commands received
            if (rospy.Time.now() - self.last_cmd_time) > self.cmd_timeout:
                with self.lock:
                    self.left_target_rpm = 0.0
                    self.right_target_rpm = 0.0
            
            # Get target RPMs
            with self.lock:
                left_target = self.left_target_rpm
                right_target = self.right_target_rpm
            
            # Compute PID outputs
            left_output = self.left_pid.compute(left_target, self.left_current_rpm)
            right_output = self.right_pid.compute(right_target, self.right_current_rpm)
            
            # Set motor speeds
            self.set_motor_speed('left', left_output)
            self.set_motor_speed('right', right_output)
            
            rate.sleep()
            
    def update_odometry(self, left_counts, right_counts, dt):
        """Update odometry from encoder counts"""
        # Convert counts to distance
        left_dist = (left_counts / self.encoder_cpr) * (2 * math.pi * self.wheel_radius)
        right_dist = (right_counts / self.encoder_cpr) * (2 * math.pi * self.wheel_radius)
        
        # Calculate linear and angular displacement
        linear_dist = (left_dist + right_dist) / 2.0
        angular_dist = (right_dist - left_dist) / self.wheel_base
        
        # Update pose
        self.theta += angular_dist
        self.x += linear_dist * math.cos(self.theta)
        self.y += linear_dist * math.sin(self.theta)
        
        # Normalize theta
        self.theta = math.atan2(math.sin(self.theta), math.cos(self.theta))
        
        # Calculate velocities
        linear_vel = linear_dist / dt
        angular_vel = angular_dist / dt
        
        # Publish odometry
        self.publish_odometry(linear_vel, angular_vel)
        
    def publish_odometry(self, linear_vel, angular_vel):
        """Publish odometry message"""
        current_time = rospy.Time.now()
        
        # Create quaternion from yaw
        odom_quat = quaternion_from_euler(0, 0, self.theta)
        
        # Publish TF transform
        t = geometry_msgs.msg.TransformStamped()
        t.header.stamp = current_time
        t.header.frame_id = "odom"
        t.child_frame_id = "base_link"
        t.transform.translation.x = self.x
        t.transform.translation.y = self.y
        t.transform.translation.z = 0.0
        t.transform.rotation.x = odom_quat[0]
        t.transform.rotation.y = odom_quat[1]
        t.transform.rotation.z = odom_quat[2]
        t.transform.rotation.w = odom_quat[3]
        self.tf_broadcaster.sendTransform(t)
        
        # Publish odometry message
        odom = Odometry()
        odom.header.stamp = current_time
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        
        # Position
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.position.z = 0.0
        odom.pose.pose.orientation.x = odom_quat[0]
        odom.pose.pose.orientation.y = odom_quat[1]
        odom.pose.pose.orientation.z = odom_quat[2]
        odom.pose.pose.orientation.w = odom_quat[3]
        
        # Velocity
        odom.twist.twist.linear.x = linear_vel
        odom.twist.twist.linear.y = 0.0
        odom.twist.twist.angular.z = angular_vel
        
        self.odom_pub.publish(odom)
        
    def cleanup(self):
        """Clean up GPIO and stop motors"""
        rospy.loginfo("Stopping motors and cleaning up GPIO")
        self.set_motor_speed('left', 0)
        self.set_motor_speed('right', 0)
        self.left_pwm.stop()
        self.right_pwm.stop()
        GPIO.cleanup()


def main():
    try:
        controller = MotorController()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    finally:
        if 'controller' in locals():
            controller.cleanup()


if __name__ == '__main__':
    main()
