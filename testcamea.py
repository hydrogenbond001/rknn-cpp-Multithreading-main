import cv2

cap = cv2.VideoCapture(0)  # 不使用 GStreamer，先测试普通接口

if not cap.isOpened():
    print("Error: Unable to open camera")
    exit()

#cap1 = cv2.VideoCapture(2)  # 不使用 GStreamer，先测试普通接口

#if not cap1.isOpened():
 #   print("Error: Unable to open camera1")
  #  exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Unable to capture frame")
        break
   # ret1, frame1 = cap1.read()
   # if not ret1:
    #    print("Error: Unable to capture frame1")
   #     break

    cv2.imshow("Camera", frame)
 #   cv2.imshow("Camera1", frame1)
    if cv2.waitKey(1) == 27:  # ESC退出
        break

cap.release()
cv2.destroyAllWindows()
