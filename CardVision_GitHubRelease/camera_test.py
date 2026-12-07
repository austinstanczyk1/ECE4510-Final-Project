import cv2
import os

#Create folder for captured images
os.makedirs("captured_cards", exist_ok=True)

#Initialize camera
camera = cv2.VideoCapture(0)

#720p resolution (matches my camera)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not camera.isOpened():
    print("No cam detected")
    exit()

#Display resolution
width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"Resolution: {width}x{height}")
print("S = Save img")
print("Q = quit")

image_count = 0

while True:
    success, frame = camera.read()

    if not success:
        print("Saving error")
        break

    cv2.imshow("CardVision Live Cam", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        filename = f"captured_cards/card_{image_count}.jpg"
        cv2.imwrite(filename, frame)
        print(f"Saved {filename}")
        image_count += 1

    elif key == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
