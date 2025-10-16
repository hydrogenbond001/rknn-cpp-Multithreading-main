// 多线程视频处理程序，包含：
// 1. 主摄像头YOLO物体检测
// 2. 侧摄像头YOLO物体检测
// 3. 主摄像头边缘检测（用于线路检测）
// 使用串口空闲中断方式进行数据通信

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <pthread.h>
#include <termios.h>
#include <sys/time.h>
#include <math.h>
#include <vector>
#include <iostream>

// OpenCV 库
#include <opencv2/opencv.hpp>

// WiringPi 库，用于 GPIO 和串口通信
#include <wiringPi.h>
#include <wiringSerial.h>

// RKNN 和 RGA 库，用于模型推理与图像处理
#include "RgaUtils.h"
#include "postprocess.h"
#include "rknn_api.h"
#include "preprocess.h"
#include "rknn_inference.h"
#include "frame_buffer.h"
#include "shared_params.h"
#include "rknn_model.h"

// 全局变量定义
int fd;                                                 // 串口文件描述符
char flag = 0;                                          // 控制标志，通过串口接收
pthread_mutex_t flag_mutex = PTHREAD_MUTEX_INITIALIZER; // 用于保护flag的互斥锁
pthread_mutex_t uart_mutex = PTHREAD_MUTEX_INITIALIZER; // 用于保护串口发送的互斥锁
// 全局帧缓冲区
FrameBuffer main_cam_buffer; // 主摄像头(摄像头2)缓冲区
FrameBuffer side_cam_buffer; // 侧摄像头(摄像头0)缓冲区
// 初始化串口
void uart_init()
{
    if ((fd = serialOpen("/dev/ttyS0", 115200)) < 0)
    {
        fprintf(stderr, "Unable to open serial device: %s\n", strerror(errno));
        return;
    }
    if (wiringPiSetup() == -1)
    {
        fprintf(stderr, "Unable to start wiringPi: %s\n", strerror(errno));
        return;
    }
    printf("UART /dev/ttyS0 initialized successfully!\n");
}

// 线程安全的串口发送函数（分散发送）
void safe_serial_send(const char *data, size_t chunk_size = 8)
{
    pthread_mutex_lock(&uart_mutex);

    size_t len = strlen(data);
    for (size_t i = 0; i < len; i += chunk_size)
    {
        size_t send_size = (i + chunk_size < len) ? chunk_size : len - i;
        write(fd, data + i, send_size);
        usleep(1000); // 添加小延迟，确保接收端能处理
    }

    pthread_mutex_unlock(&uart_mutex);
}

// 线程安全的获取flag值
char get_flag()
{
    pthread_mutex_lock(&flag_mutex);
    char current_flag = flag;
    pthread_mutex_unlock(&flag_mutex);
    return current_flag;
}

// 线程安全的设置flag值
void set_flag(char new_flag)
{
    pthread_mutex_lock(&flag_mutex);
    flag = new_flag;
    pthread_mutex_unlock(&flag_mutex);
}

// 线路检测相关函数
void split_hsv_channels(const cv::Mat &hsv_image, cv::Mat &h, cv::Mat &s, cv::Mat &v)
{
    std::vector<cv::Mat> hsv_channels;
    cv::split(hsv_image, hsv_channels); // 分离通道
    h = hsv_channels[0];
    s = hsv_channels[1];
    v = hsv_channels[2];
}

// 线路检测处理函数
// void process_frame(cv::Mat frame, cv::Scalar left_lower_hsv, cv::Scalar left_upper_hsv,
//                    cv::Scalar right_lower_hsv, cv::Scalar right_upper_hsv,
//                    cv::Mat kernel, std::vector<cv::Vec4i> &lines)
// {
//     // 获取图像的高度和宽度
//     int height = frame.rows;
//     int width = frame.cols;

//     // 定义感兴趣区域ROI
//     int x1 = width / 3 + 50;
//     int y1 = height / 5;
//     int x2 = 3 * width / 4 + 50;
//     int y2 = 4 * height / 4 - 20;
//     cv::Mat roi = frame(cv::Rect(x1, y1, x2 - x1, y2 - y1));
void process_frame(cv::Mat frame,
                   cv::Mat kernel, std::vector<cv::Vec4i> &lines,
                   int roi_x1, int roi_y1, int roi_x2, int roi_y2)
{
    // 使用传入的ROI参数
    cv::Mat roi = frame(cv::Rect(roi_x1, roi_y1, roi_x2 - roi_x1, roi_y2 - roi_y1));
    // 将图像从BGR转换为HSV格式
    cv::Mat hsv_image;
    cv::cvtColor(roi, hsv_image, cv::COLOR_BGR2HSV);

    // HSV格式分离h空间，s空间
    cv::Mat h, s, v;
    split_hsv_channels(hsv_image, h, s, v);

    // 自适应阈值
    cv::Mat binary_img;
    cv::adaptiveThreshold(
        h, binary_img, 255,
        cv::ADAPTIVE_THRESH_GAUSSIAN_C,
        cv::THRESH_BINARY,
        23, 4);

    // 高斯模糊
    cv::GaussianBlur(binary_img, binary_img, cv::Size(1, 1), 0);

    // 边缘检测
    cv::Mat edges;
    cv::Canny(binary_img, edges, 70, 150);

    // 霍夫变换检测直线
    cv::HoughLinesP(edges, lines, 1, CV_PI / 720, 160, 100, 60);

    // 在图像上绘制直线
    for (size_t i = 0; i < lines.size(); i++)
    {
        cv::line(roi, cv::Point(lines[i][0], lines[i][1]),
                 cv::Point(lines[i][2], lines[i][3]),
                 cv::Scalar(0, 255, 0), 2);
    }
}

// 发送线路斜率数据的函数
void send_slope_data(const std::vector<cv::Vec4i> &lines)
{
    if (!lines.empty())
    {
        int index_of_lowest_line = 0; // 记录最下面直线的索引
        int max_y2 = lines[0][3];     // 初始化为第一条直线的y2值

        // 找到最下面的直线
        for (size_t i = 1; i < lines.size(); i++)
        {
            if (lines[i][3] > max_y2)
            {
                max_y2 = lines[i][1];
                index_of_lowest_line = i;
            }
        }

        // 获取最下面的直线的坐标
        int x1 = lines[index_of_lowest_line][0];
        int y1 = lines[index_of_lowest_line][1];
        int x2 = lines[index_of_lowest_line][2];
        int y2 = lines[index_of_lowest_line][3];

        // 计算斜率
        if (x2 - x1 != 0)
        {
            // 计算斜率（乘以100调整到较大的范围）
            float slope = 10 * (180.0 / CV_PI) * (10.0 * (y2 - y1) / (x2 - x1));
            if (slope < 2000)
            {
                // 计算中点
                int midpoint_x = (x1 + x2) / 2;
                int midpoint_y = (y1 + y2) / 2;

                // 打印中点和斜率信息
                printf("%d %d %.0f\n", midpoint_x, midpoint_y, slope);

                // 构造发送数据
                char slope_buffer[64];
                snprintf(slope_buffer, sizeof(slope_buffer), "%.0f    %d", slope, midpoint_y);

                // 分散发送数据
                safe_serial_send("\x07"); // 起始字节
                safe_serial_send(slope_buffer);
                safe_serial_send("\xFE"); // 结束字节
            }
        }
        printf("\r\n");
    }
}

// 主摄像头读取线程
void *main_camera_reader_thread(void *arg)
{
    cv::VideoCapture cap(2); // 主摄像头ID
    if (!cap.isOpened())
    {
        std::cerr << "无法打开主摄像头" << std::endl;
        return NULL;
    }

    cv::Mat frame;
    while (true)
    {
        cap >> frame;
        if (frame.empty())
        {
            // usleep(10000);
            continue;
        }
        main_cam_buffer.addFrame(frame);
        // usleep(10000);
    }
    cap.release();
    return NULL;
}

// 侧摄像头读取线程
void *side_camera_reader_thread(void *arg)
{
    cv::VideoCapture cap(0); // 侧摄像头ID
    if (!cap.isOpened())
    {
        std::cerr << "无法打开侧摄像头" << std::endl;
        return NULL;
    }

    cv::Mat frame;
    while (true)
    {
        cap >> frame;
        if (frame.empty())
        {
            usleep(10000);
            continue;
        }
        side_cam_buffer.addFrame(frame);
        usleep(10000);
    }
    cap.release();
    return NULL;
}
// 主摄像头处理线程
void *main_camera_processing_thread(void *arg)
{
    YoloThreadArgs *args = static_cast<YoloThreadArgs *>(arg);
    std::mutex display_mutex;
    while (true)
    {
        auto frame_data = main_cam_buffer.getFrame();
        char flag = get_flag();

        cv::Mat result = run_inference(*(args->ctx), args->io_num, args->output_attrs,
                                       frame_data.frame, args->width, args->height,
                                       args->channel, args->box_conf_threshold,
                                       args->nms_threshold, args->fd, flag);
        // 显示结果（线程安全方式）
        {
            std::lock_guard<std::mutex> lock(display_mutex);
            if (!result.empty())
            {
                cv::imshow("main Inference Result", result);
                cv::waitKey(1); // 必须调用，但最小延迟
            }
        }
        usleep(1000);
    }
    return NULL;
}

// 侧摄像头处理线程
void *side_camera_processing_thread(void *arg)
{
    YoloThreadArgs *args = static_cast<YoloThreadArgs *>(arg);
    std::mutex display_mutex;
    while (true)
    {
        auto frame_data = side_cam_buffer.getFrame();
        char flag = get_flag();
        std::cerr << "side video is running!" << std::endl;
        // if (flag == 'r' || flag == 'g' || flag == 'b' || flag == 'F')
        // {
        cv::Mat result = run_inference4SideVideo(*(args->ctx), args->io_num, args->output_attrs,
                                                 frame_data.frame, args->width, args->height,
                                                 args->channel, args->box_conf_threshold,
                                                 args->nms_threshold, args->fd, flag);
        // }
        // 显示结果（线程安全方式）
        {
            std::lock_guard<std::mutex> lock(display_mutex);
            if (!result.empty())
            {
                cv::imshow("side Inference Result", result);
                cv::waitKey(1); // 必须调用，但最小延迟
            }
        }
        usleep(1000);
    }
    return NULL;
}
void *line_detection_thread(void *arg)
{
    LineDetectionArgs *args = static_cast<LineDetectionArgs *>(arg);

    // 初始化处理参数
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2, 2));

    while (true)
    {
        auto frame_data = side_cam_buffer.getFrame();

        // 处理帧以检测线路
        std::vector<cv::Vec4i> lines;
        process_frame(frame_data.frame, kernel, lines,
                      args->roi_x1, args->roi_y1, args->roi_x2, args->roi_y2);

        if (get_flag() == 'a' && !lines.empty())
        {
            send_slope_data(lines);
        }
        usleep(1000);
    }
    return NULL;
}
// 串口监听线程
void *uart_listener_thread(void *arg)
{
    while (true)
    {
        if (serialDataAvail(fd))
        {
            char received = serialGetchar(fd);
            set_flag(received);
            printf("\r\nflag is : %c    ", received);

            // 如果收到'c'，重置flag
            if (received == 'c')
            {
                set_flag(0);
            }
        }
        usleep(10000); // 10ms检查一次
    }
    return NULL;
}

int main(int argc, char **argv)
{
    // 初始化串口
    uart_init();

    // 初始化主摄像头模型
    RKNNModel main_model;
    if (!main_model.init("/home/orangepi/rknn-cpp-Multithreading-main/model/RK3588/yolov5s.rknn"))
    {
        fprintf(stderr, "Main camera model init failed!\n");
        return -1;
    }

    // 初始化副摄像头模型（独立上下文）
    RKNNModel side_model;
    if (!side_model.init("/home/orangepi/rknn-cpp-Multithreading-main/model/RK3588/yolov5s.rknn"))
    {
        fprintf(stderr, "Side camera model init failed!\n");
        return -1;
    }

    // for object----------------------------------------------------------------------------------------------

    // 初始化RKNN模型
    // int ret;
    // rknn_context ctx;
    // int img_width = 0;
    // int img_height = 0;
    // int img_channel = 0;
    // const float nms_threshold = NMS_THRESH;
    // const float box_conf_threshold = BOX_THRESH;
    // struct timeval start_time, stop_time;
    // const char *model_name = "/home/orangepi/rknn-cpp-Multithreading-main/model/RK3588/yolov5s.rknn";

    // printf("Loading model...\n");
    // int model_data_size = 0;
    // unsigned char *model_data = load_model(model_name, &model_data_size);
    // ret = rknn_init(&ctx, model_data, model_data_size, 0, NULL);
    // if (ret < 0)
    // {
    //     printf("rknn_init error ret=%d\n", ret);
    //     return -1;
    // }
    // rknn_input_output_num io_num;
    // ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    // if (ret < 0)
    // {
    //     printf("rknn_query error ret=%d\n", ret);
    //     return -1;
    // }

    // rknn_tensor_attr input_attrs[io_num.n_input];
    // memset(input_attrs, 0, sizeof(input_attrs));
    // for (int i = 0; i < io_num.n_input; i++)
    // {
    //     input_attrs[i].index = i;
    //     ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
    //     if (ret < 0)
    //     {
    //         printf("rknn_query error ret=%d\n", ret);
    //         return -1;
    //     }
    //     // dump_tensor_attr(&(input_attrs[i]));
    // }

    // rknn_tensor_attr output_attrs[io_num.n_output];
    // memset(output_attrs, 0, sizeof(output_attrs));
    // for (int i = 0; i < io_num.n_output; i++)
    // {
    //     output_attrs[i].index = i;
    //     ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
    //     // dump_tensor_attr(&(output_attrs[i]));
    // }

    // int channel = 3;
    // int width = 0;
    // int height = 0;
    // if (input_attrs[0].fmt == RKNN_TENSOR_NCHW)
    // {
    //     channel = input_attrs[0].dims[1];
    //     height = input_attrs[0].dims[2];
    //     width = input_attrs[0].dims[3];
    // }
    // else
    // {
    //     height = input_attrs[0].dims[1];
    //     width = input_attrs[0].dims[2];
    //     channel = input_attrs[0].dims[3];
    // }

    // rknn_input inputs[1];
    // memset(inputs, 0, sizeof(inputs));
    // inputs[0].index = 0;
    // inputs[0].type = RKNN_TENSOR_UINT8;
    // inputs[0].size = width * height * channel;
    // inputs[0].fmt = RKNN_TENSOR_NHWC;
    // inputs[0].pass_through = 0;
    // for object----------------------------------------------------------------------------------------------

    // 主摄像头参数
    YoloThreadArgs main_args;
    main_args.ctx = main_model.get_context_ptr();
    main_args.io_num = main_model.get_io_num();
    main_args.output_attrs = const_cast<rknn_tensor_attr *>(main_model.get_output_attrs().data());
    main_args.width = main_model.get_input_width();
    main_args.height = main_model.get_input_height();
    main_args.channel = main_model.get_input_channels();
    main_args.box_conf_threshold = BOX_THRESH; // 确保已定义
    main_args.nms_threshold = NMS_THRESH;      // 确保已定义
    main_args.fd = fd;
    main_args.camera_id = 2;

    // 初始化side_args参数...
    YoloThreadArgs side_args;
    side_args.ctx = side_model.get_context_ptr();
    side_args.io_num = side_model.get_io_num();
    side_args.output_attrs = const_cast<rknn_tensor_attr *>(side_model.get_output_attrs().data());
    side_args.width = side_model.get_input_width();
    side_args.height = side_model.get_input_height();
    side_args.channel = side_model.get_input_channels();
    side_args.box_conf_threshold = BOX_THRESH; // 确保已定义
    side_args.nms_threshold = NMS_THRESH;      // 确保已定义
    side_args.fd = fd;
    side_args.camera_id = 0;


    // YoloThreadArgs side_args;
    // side_args.ctx = side_model.get_context_ptr();
    // side_args.width = side_model.get_input_width();
    // side_args.height = main_model.get_input_height();
    // // YoloThreadArgs side_args = main_args; // 复制主摄像头参数
    // side_args.camera_id = 0; // 侧摄像头ID

    // 准备线路检测参数
    // LineDetectionArgs line_args;
    // line_args.buffer = &side_cam_buffer; // 使用侧摄像头缓冲区
    // line_args.camera_id = 0;
    // // 设置ROI区域（根据实际摄像头分辨率调整）
    // cv::VideoCapture cap(0);
    // int frame_width = cap.get(cv::CAP_PROP_FRAME_WIDTH);
    // int frame_height = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    // line_args.roi_x1 = frame_width / 3 + 50;      // 约263
    // line_args.roi_y1 = frame_height / 5;          // 96
    // line_args.roi_x2 = 3 * frame_width / 4 + 50;  // 530
    // line_args.roi_y2 = 4 * frame_height / 4 - 20; // 460

    // 创建线程
    pthread_t main_reader_tid, side_reader_tid;
    pthread_t main_processor_tid, side_processor_tid;
    // pthread_t line_detection_tid, uart_listener_tid;

    // 启动摄像头读取线程
    pthread_create(&main_reader_tid, NULL, main_camera_reader_thread, NULL);
    // pthread_create(&side_reader_tid, NULL, side_camera_reader_thread, NULL);

    // 启动处理线程
    pthread_create(&main_processor_tid, NULL, main_camera_processing_thread, &main_args);
    // pthread_create(&side_processor_tid, NULL, side_camera_processing_thread, &side_args);
    // pthread_create(&line_detection_tid, NULL, line_detection_thread, NULL);
    // pthread_create(&uart_listener_tid, NULL, uart_listener_thread, NULL);

    // 等待线程
    pthread_join(main_reader_tid, NULL);
    // pthread_join(side_reader_tid, NULL);
    pthread_join(main_processor_tid, NULL);
    // pthread_join(side_processor_tid, NULL);
    // pthread_join(line_detection_tid, NULL);
    // pthread_join(uart_listener_tid, NULL);

    // 清理资源
    // rknn_destroy(ctx);
    cv::destroyAllWindows();
    serialClose(fd);

    return 0;
}