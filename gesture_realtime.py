import cv2
import mediapipe as mp
import numpy as np
import time

# MediaPipe Hands initialize
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

def detect_gesture(landmarks):
    """
    Hand landmarks se gesture detect karo
    Landmarks: 0-20 points on hand
    """
    # Landmark points
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    middle_tip = landmarks[12]
    ring_tip = landmarks[16]
    pinky_tip = landmarks[20]
    
    thumb_ip = landmarks[3]
    index_mcp = landmarks[5]
    middle_mcp = landmarks[9]
    ring_mcp = landmarks[13]
    pinky_mcp = landmarks[17]
    wrist = landmarks[0]
    
    # Finger status check (up = True, down = False)
    index_up = index_tip.y < index_mcp.y
    middle_up = middle_tip.y < middle_mcp.y
    ring_up = ring_tip.y < ring_mcp.y
    pinky_up = pinky_tip.y < pinky_mcp.y
    thumb_up = thumb_tip.y < thumb_ip.y
    
    # Distance helper function
    def dist(p1, p2):
        return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)
    
    # === GESTURE DETECTION ===
    
    # 1. OPEN PALM - All fingers up
    if index_up and middle_up and ring_up and pinky_up:
        return "OPEN PALM ✋"
    
    # 2. FIST - All fingers down
    if not index_up and not middle_up and not ring_up and not pinky_up:
        return "FIST ✊"
    
    # 3. THUMBS UP - Only thumb up
    if thumb_up and not index_up and not middle_up and not ring_up and not pinky_up:
        return "THUMBS UP 👍"
    
    # 4. THUMBS DOWN - Only thumb down, others up
    if not thumb_up and index_up and middle_up and ring_up and pinky_up:
        return "THUMBS DOWN 👎"
    
    # 5. PEACE/VICTORY - Index and middle up
    if index_up and middle_up and not ring_up and not pinky_up:
        return "PEACE/VICTORY ✌️"
    
    # 6. OK SIGN - Thumb and index forming circle
    if dist(thumb_tip, index_tip) < 0.05 and not middle_up:
        return "OK SIGN 👌"
    
    # 7. POINTING - Only index up
    if index_up and not middle_up and not ring_up and not pinky_up:
        return "POINTING ☝️"
    
    # 8. CALL ME - Thumb and pinky up
    if thumb_up and pinky_up and not index_up and not middle_up and not ring_up:
        return "CALL ME 🤙"
    
    # 9. ROCK - Index and pinky up
    if index_up and pinky_up and not middle_up and not ring_up:
        return "ROCK 🤘"
    
    # 10. THREE - Index, middle, ring up
    if index_up and middle_up and ring_up and not pinky_up:
        return "THREE 🤟"
    
    return "UNKNOWN"


def main():
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Webcam nahi mil rahi!")
        return
    
    print("✅ Webcam open ho gayi!")
    print("🛑 Quit karne ke liye 'q' dabao")
    
    gesture_history = []
    last_gesture = ""
    stable_count = 0
    
    while True:
        success, frame = cap.read()
        if not success:
            print("❌ Frame nahi aa rahi")
            break
        
        # Flip for mirror effect
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        
        # RGB conversion for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        gesture_text = ""
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw hand skeleton
                mp_draw.draw_landmarks(
                    frame, 
                    hand_landmarks, 
                    mp_hands.HAND_CONNECTIONS
                )
                
                # Get gesture
                landmarks = hand_landmarks.landmark
                gesture_text = detect_gesture(landmarks)
                
                # Stabilize gesture (3 frames consistent)
                gesture_history.append(gesture_text)
                if len(gesture_history) > 3:
                    gesture_history.pop(0)
                
                if len(gesture_history) == 3:
                    if gesture_history[0] == gesture_history[1] == gesture_history[2]:
                        if gesture_text != last_gesture:
                            last_gesture = gesture_text
                            print(f"🎯 Detected: {gesture_text}")
        
        # Display gesture on screen
        if gesture_text:
            # Background box
            cv2.rectangle(frame, (10, 10), (400, 70), (0, 150, 0), -1)
            cv2.putText(
                frame, 
                f"Gesture: {gesture_text}", 
                (20, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                (255, 255, 255), 
                2
            )
        
        # Instructions
        cv2.putText(
            frame,
            "Press 'q' to quit",
            (10, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (100, 100, 100),
            1
        )
        
        # Show frame
        cv2.imshow("Hand Gesture Recognition", frame)
        
        # Quit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("👋 Bye! Webcam band kiya.")


if __name__ == "__main__":
    main()
