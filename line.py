import cv2
import numpy as np

def detect_lanes(image_path, output_path='output.jpg'):
    # 1. 读取图片
    image = cv2.imread(image_path)
    if image is None:
        print("Error: 无法读取图片")
        return
    
    # 2. 定义HSV颜色范围（针对白色和黄色车道线）
    white_lower = np.array([70, 20, 200])
    white_upper = np.array([111, 70, 255])
    yellow_lower = np.array([100, 20, 200])
    yellow_upper = np.array([160, 70, 255])
    
    # 3. 预处理
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # 创建颜色掩膜
    white_mask = cv2.inRange(hsv, white_lower, white_upper)
    yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
    combined_mask = cv2.bitwise_or(white_mask, yellow_mask)
    
    # 形态学操作（去噪）
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # 4. 边缘检测
    blurred = cv2.GaussianBlur(mask, (5,5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    
    cv2.imshow('edges Detection', edges)
       
    # 5. 感兴趣区域(ROI)掩膜
    height, width = edges.shape
    vertices = np.array([[
        (width*0.1, height),
        (width*0.45, height*0.6),
        (width*0.55, height*0.6),
        (width*0.9, height)
    ]], dtype=np.int32)
    
    roi_mask = np.zeros_like(edges)
    cv2.fillPoly(roi_mask, vertices, 255)
    masked_edges = cv2.bitwise_and(edges, roi_mask)
    
    # 6. 霍夫变换检测直线
    lines = cv2.HoughLinesP(masked_edges, 
                           rho=1, 
                           theta=np.pi/180, 
                           threshold=50, 
                           minLineLength=50, 
                           maxLineGap=100)
    
    # 7. 绘制检测到的车道线
    line_image = np.zeros_like(image)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(line_image, (x1,y1), (x2,y2), (0,255,0), 5)
    
    # 8. 合并原始图像和车道线
    result = cv2.addWeighted(image, 0.8, line_image, 1, 0)
    
    # 9. 保存并显示结果
#    cv2.imwrite(hsv, result)
    cv2.imshow('Lane Detection', result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# 使用示例
detect_lanes('1111.jpg')
#detect_lanes('1245.png')