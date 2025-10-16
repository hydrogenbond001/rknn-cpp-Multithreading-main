#ifndef SHARED_PARAMS_H
#define SHARED_PARAMS_H

#include <rknn_api.h>
#include <opencv2/opencv.hpp>

// 全局常量
extern const cv::Mat KERNEL;
// 添加线路检测参数结构
struct LineDetectionArgs
{
    FrameBuffer *buffer; // 指向使用的帧缓冲区
    int camera_id;       // 摄像头ID（用于标识）
    int roi_x1, roi_y1;  // ROI区域坐标
    int roi_x2, roi_y2;
};

// 线程参数结构
struct YoloThreadArgs
{
    rknn_context *ctx;
    rknn_input_output_num io_num;
    rknn_tensor_attr *output_attrs;
    int width;
    int height;
    int channel;
    float box_conf_threshold;
    float nms_threshold;
    int fd;
    int camera_id; // 新增摄像头ID参数
};

#endif // SHARED_PARAMS_H