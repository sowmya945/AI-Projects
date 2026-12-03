import cv2
import time

camera = cv2.VideoCapture(0)
start = time.time()

while time.time() - start < 10:
    ok, frame = camera.read()
    if not ok:
        print("Camera not reading")
        break
    cv2.imshow("Test", frame)
    key = cv2.waitKey(30) & 0xFF
    if key != 255:
        print("Key detected:", key)

camera.release()
cv2.destroyAllWindows()
for _ in range(5):
    cv2.waitKey(1)
print("Finished")