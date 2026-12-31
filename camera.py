import cv2
import numpy as np

cam = cv2.VideoCapture(2)

if not cam.isOpened():
    print("Unable to open camera.")
    exit(1)

frameflag= False
X1,Y1 = 0.25,0.25
X2,Y2 = 0.75,0.75


while True:
    ret, frame = cam.read()


    if not ret:
        print("Unable to read camera.")
        break

    height, width = frame.shape[:2]
    x1 = int(X1 * width)
    y1 = int(Y1 * height)
    x2 = int(X2 * width)
    y2 = int(Y2 * height)
    roi = frame[y1:y2, x1:x2].copy() #independent arrray
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2) #roi rectangle 
    cv2.imshow("Frame", frame)
    cv2.imshow("ROI", roi)



    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    if frameflag is not True:
        print("height=",frame.shape[0])
        print("width=",frame.shape[1])
        print("channels=",frame.shape[2])
        print(frame.dtype)
        frameflag = True
cam.release()
cv2.destroyAllWindows()

