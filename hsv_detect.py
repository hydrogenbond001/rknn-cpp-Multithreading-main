import cv2
import numpy as np

def get_4x4_hsv_values(image_path):
    # 读取图片
    img = cv2.imread(image_path)
    if img is None:
        print("错误：无法读取图片")
        return None
    
    # 转换为HSV颜色空间
    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # 获取图片尺寸
    height, width = hsv_img.shape[:2]
    
    # 生成4x4网格坐标
    grid_points = []
    for i in range(1, 5):  # 垂直方向4等分
        y = int(height * i / 5)
        for j in range(1, 5):  # 水平方向4等分
            x = int(width * j / 5)
            grid_points.append((x, y))
    
    # 获取每个点的HSV值
    hsv_values = []
    for point in grid_points:
        x, y = point
        # 获取该点的HSV值（注意OpenCV中是BGR顺序，HSV是H,S,V）
        hsv = hsv_img[y, x]
        hsv_values.append({
            'position': (x, y),
            'HSV': tuple(hsv),
            'H': hsv[0],  # 色相 (0-180)
            'S': hsv[1],  # 饱和度 (0-255)
            'V': hsv[2]   # 明度 (0-255)
        })
    
    return hsv_values

# 使用示例
if __name__ == "__main__":
    # 替换为你的图片路径
    image_path = "1111.jpg"
    
    # 获取HSV值
    results = get_4x4_hsv_values(image_path)
    
    # 打印结果
    if results:
        print(f"{'坐标':<10} | {'HSV值':<15} | {'H(色相)':<8} | {'S(饱和度)':<10} | {'V(明度)':<8}")
        print("-" * 65)
        for item in results:
            pos = item['position']
            hsv = item['HSV']
            print(f"({pos[0]:<4},{pos[1]:<4}) | {str(hsv):<15} | {item['H']:<8} | {item['S']:<10} | {item['V']:<8}")
        
        # 可选：在图片上标记这些点
        img = cv2.imread(image_path)
        for item in results:
            x, y = item['position']
            cv2.circle(img, (x, y), 5, (0, 0, 255), -1)  # 红色圆点标记
            cv2.putText(img, f"H:{item['H']}", (x+10, y-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        
        cv2.imshow("Image with 4x4 HSV Points", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()