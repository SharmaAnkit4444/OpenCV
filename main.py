import cv2
import mediapipe as mp

# Initialize MediaPipe Hand modules
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Setup hand detection model
# min_detection_confidence: How sure the AI must be to start tracking
# min_tracking_confidence: How sure it must be to continue tracking
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Initialize webcam
cap = cv2.VideoCapture(0)

print("Press 'q' to exit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Flip the image horizontally for a selfie-view display
    frame = cv2.flip(frame, 1)

    # MediaPipe needs RGB, but OpenCV uses BGR
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process the frame and find hands
    results = hands.process(rgb_frame)

    # Draw hand landmarks if any are detected
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw the connections (lines) and landmarks (dots)
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Example: Extracting specific coordinates (Index Finger Tip)
            # Landmark 8 is the tip of the index finger
            for id, lm in enumerate(hand_landmarks.landmark):
                h, w, c = frame.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                
                if id == 8: # Index finger tip
                    cv2.circle(frame, (cx, cy), 15, (255, 0, 255), cv2.FILLED)

    # Show the final output
    cv2.imshow("Hand Tracker", frame)

    # Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()