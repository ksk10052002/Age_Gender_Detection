from deepface import DeepFace
import cv2

cap = cv2.VideoCapture(0)

# Lower resolution for speed
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

frame_count = 0

last_text = "Detecting..."
last_face = None

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    # Run AI every 15 frames
    if frame_count % 15 == 0:

        try:

            results = DeepFace.analyze(
                frame,
                actions=['age', 'gender'],
                detector_backend='opencv',
                enforce_detection=False
            )

            # If single face
            if not isinstance(results, list):
                results = [results]

            for result in results:

                # Get face area
                face = result['region']

                x = face['x']
                y = face['y']
                w = face['w']
                h = face['h']

                age = result['age']

                gender = max(
                    result['gender'],
                    key=result['gender'].get
                )

                last_text = f"{gender}, Age: {age}"

                last_face = (x, y, w, h)

        except Exception as e:
            print(e)

    # Draw face box
    if last_face:

        x, y, w, h = last_face

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            last_text,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

    cv2.imshow("Age & Gender Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
