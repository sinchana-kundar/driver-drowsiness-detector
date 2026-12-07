import cv2

for i in range(5):
    print(f"Trying camera index {i}")
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)

    if cap.isOpened():
        print(f"✅ Camera opened at index {i}")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            cv2.imshow(f"Camera Index {i}", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        break
    else:
        print(f"❌ Camera NOT available at index {i}")
