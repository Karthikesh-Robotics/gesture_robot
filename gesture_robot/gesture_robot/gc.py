#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
import cv2
import numpy as np
import math
from typing import List, Tuple, Optional
from dataclasses import dataclass
import mediapipe as mp


@dataclass
class HandLandmarks:
    landmarks: List[Tuple[int, int]]
    landmark_list: Optional[List] = None
    hand_detected: bool = False


class HandGestureController(Node):
    
    def __init__(self):
        super().__init__('hand_gesture_controller')
        
        self.declare_parameter('linear_speed', 0.5)
        self.declare_parameter('angular_speed', 0.5)
        
        self.linear_speed = self.get_parameter('linear_speed').get_parameter_value().double_value
        self.angular_speed = self.get_parameter('angular_speed').get_parameter_value().double_value
        
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.get_logger().error("Cannot open camera")
            rclpy.shutdown()
            return
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        self.timer = self.create_timer(0.033, self.process_frame)
        
        self.finger_count_history = []
        self.history_size = 5
        
        self.gesture_map = {
            0: "STOP",
            1: "FORWARD",
            2: "BACKWARD", 
            3: "RIGHT",
            4: "LEFT",
            5: "EMERGENCY_STOP"
        }
        
        self.calibration_mode = False
        
        self.fingertip_ids = [4, 8, 12, 16, 20]
        self.pip_ids = [3, 6, 10, 14, 18]
        
        self.get_logger().info("MediaPipe Hand Gesture Controller initialized")
        self.get_logger().info("Gesture Controls:")
        self.get_logger().info("0 fingers (fist) = Stop")
        self.get_logger().info("1 finger = Move Forward")
        self.get_logger().info("2 fingers = Move Backward") 
        self.get_logger().info("3 fingers = Turn Right")
        self.get_logger().info("4 fingers = Turn Left")
        self.get_logger().info("5 fingers = Emergency Stop")
        self.get_logger().info("Press 'c' to enter calibration mode")
        self.get_logger().info("Press 'r' to reset gesture mapping")
    
    def __del__(self):
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
    
    def detect_hand_landmarks(self, frame: np.ndarray) -> HandLandmarks:
        landmarks = HandLandmarks(landmarks=[], hand_detected=False)
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = self.hands.process(rgb_frame)
        
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            landmarks.hand_detected = True
            landmarks.landmark_list = hand_landmarks
            
            h, w, _ = frame.shape
            landmark_points = []
            
            for lm in hand_landmarks.landmark:
                cx, cy = int(lm.x * w), int(lm.y * h)
                landmark_points.append((cx, cy))
            
            landmarks.landmarks = landmark_points
        
        return landmarks
    
    def is_finger_extended(self, landmarks: List[Tuple[int, int]], finger_idx: int) -> bool:
        if finger_idx == 0:
            thumb_tip = landmarks[4]
            thumb_mcp = landmarks[2]
            wrist = landmarks[0]
            
            tip_dist = abs(thumb_tip[0] - wrist[0])
            mcp_dist = abs(thumb_mcp[0] - wrist[0])
            
            return tip_dist > mcp_dist + 20
        
        else:
            tip_idx = self.fingertip_ids[finger_idx]
            pip_idx = self.pip_ids[finger_idx]
            
            tip_y = landmarks[tip_idx][1]
            pip_y = landmarks[pip_idx][1]
            
            return tip_y < pip_y - 10
    
    def count_fingers_mediapipe(self, landmarks: HandLandmarks, frame: np.ndarray) -> int:
        if not landmarks.hand_detected or not landmarks.landmarks:
            return 0
        
        finger_count = 0
        extended_fingers = []
        
        for finger_idx in range(5):
            if self.is_finger_extended(landmarks.landmarks, finger_idx):
                finger_count += 1
                extended_fingers.append(finger_idx)
                
                tip_idx = self.fingertip_ids[finger_idx]
                tip_pos = landmarks.landmarks[tip_idx]
                
                color = (255, 0, 255) if finger_idx == 0 else (0, 255, 0)
                cv2.circle(frame, tip_pos, 10, color, -1)
                cv2.circle(frame, tip_pos, 15, (255, 255, 0), 2)
                
                finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
                cv2.putText(frame, finger_names[finger_idx], 
                           (tip_pos[0] - 30, tip_pos[1] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return finger_count
    
    def draw_hand_landmarks(self, frame: np.ndarray, landmarks: HandLandmarks):
        if landmarks.hand_detected and landmarks.landmark_list:
            self.mp_draw.draw_landmarks(
                frame, 
                landmarks.landmark_list, 
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
                self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2)
            )
    
    def get_stable_finger_count(self, current_count: int) -> int:
        self.finger_count_history.append(current_count)
        
        if len(self.finger_count_history) > self.history_size:
            self.finger_count_history.pop(0)
        
        if current_count == 1:
            if len(self.finger_count_history) >= 2:
                recent_ones = sum(1 for count in self.finger_count_history[-2:] if count == 1)
                if recent_ones >= 1:
                    return 1
        
        if len(self.finger_count_history) >= 3:
            recent_history = self.finger_count_history[-3:]
            return max(set(recent_history), key=recent_history.count)
        else:
            return current_count
    
    def publish_velocity(self, finger_count: int):
        cmd_vel = Twist()
        
        action = self.gesture_map.get(finger_count, "STOP")
        
        if action == "FORWARD":
            cmd_vel.linear.x = self.linear_speed
            cmd_vel.angular.z = 0.0
            self.get_logger().info(f"{finger_count} finger(s) detected: Moving Forward")
        
        elif action == "BACKWARD":
            cmd_vel.linear.x = -self.linear_speed
            cmd_vel.angular.z = 0.0
            self.get_logger().info(f"{finger_count} finger(s) detected: Moving Backward")
        
        elif action == "RIGHT":
            cmd_vel.linear.x = 0.0
            cmd_vel.angular.z = -self.angular_speed
            self.get_logger().info(f"{finger_count} finger(s) detected: Turning Right")
        
        elif action == "LEFT":
            cmd_vel.linear.x = 0.0
            cmd_vel.angular.z = self.angular_speed
            self.get_logger().info(f"{finger_count} finger(s) detected: Turning Left")
        
        elif action == "EMERGENCY_STOP":
            cmd_vel.linear.x = 0.0
            cmd_vel.angular.z = 0.0
            self.get_logger().warn(f"{finger_count} fingers detected: EMERGENCY STOP!")
        
        else:
            cmd_vel.linear.x = 0.0
            cmd_vel.angular.z = 0.0
        
        self.cmd_vel_pub.publish(cmd_vel)
    
    def process_frame(self):
        ret, frame = self.cap.read()
        
        if not ret or frame is None:
            self.get_logger().warn("Empty frame received")
            return
        
        frame = cv2.flip(frame, 1)
        
        landmarks = self.detect_hand_landmarks(frame)
        
        self.draw_hand_landmarks(frame, landmarks)
        
        raw_finger_count = self.count_fingers_mediapipe(landmarks, frame)
        
        stable_finger_count = self.get_stable_finger_count(raw_finger_count)
        
        self.publish_velocity(stable_finger_count)
        
        gesture_text = f"Fingers: {stable_finger_count} (Raw: {raw_finger_count})"
        cv2.putText(frame, gesture_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        status_text = self.gesture_map.get(stable_finger_count, "STOP")
        
        cv2.putText(frame, status_text, (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        hand_status = "DETECTED" if landmarks.hand_detected else "NO HAND"
        cv2.putText(frame, f"Hand: {hand_status}", (10, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        
        if self.calibration_mode:
            cv2.putText(frame, "CALIBRATION MODE", (10, frame.shape[0] - 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, "Press 0-5 to set gesture", (10, frame.shape[0] - 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            cv2.putText(frame, "Press ESC to exit", (10, frame.shape[0] - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        
        cv2.imshow("MediaPipe Hand Gesture Control", frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if self.calibration_mode:
            if key in [ord('0'), ord('1'), ord('2'), ord('3'), ord('4'), ord('5')]:
                target_fingers = int(chr(key))
                if landmarks.hand_detected:
                    actions = ["STOP", "FORWARD", "BACKWARD", "RIGHT", "LEFT", "EMERGENCY_STOP"]
                    self.gesture_map[stable_finger_count] = actions[target_fingers]
                    self.get_logger().info(f"Mapped {stable_finger_count} fingers to {self.gesture_map[stable_finger_count]}")
                    self.calibration_mode = False
        else:
            if key == ord('c'):
                self.calibration_mode = True
                self.get_logger().info("Entered calibration mode. Show gesture and press 0-5 to map it.")
            elif key == ord('r'):
                self.gesture_map = {
                    0: "STOP",
                    1: "FORWARD",
                    2: "BACKWARD", 
                    3: "RIGHT",
                    4: "LEFT",
                    5: "EMERGENCY_STOP"
                }
                self.get_logger().info("Reset gesture mapping to default")
        
        if key == 27 or key == ord('q'):
            self.get_logger().info("Shutting down MediaPipe hand gesture controller")
            rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    
    try:
        node = HandGestureController()
        rclpy.spin(node)
    except Exception as e:
        print(f"Exception in hand gesture controller: {e}")
        return -1
    finally:
        rclpy.shutdown()
        cv2.destroyAllWindows()
    
    return 0


if __name__ == '__main__':
    main()
