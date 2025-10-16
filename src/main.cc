// this is for video detect and line_detected with usart communicatation
// you can switch them in cmakelist.txt

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <termios.h>
#include <sys/time.h>
#include <pthread.h>
#include <math.h>
#include <fstream>
#include <iostream>
#include <vector>
#include <dlfcn.h>

// OpenCV 库
#include <opencv2/opencv.hpp>

// WiringPi 库，用于 GPIO 和串口通信
#include <wiringPi.h>
#include <wiringSerial.h>

// RKNN 和 RGA 库，使用于模型推理与图像处理
#include "RgaUtils.h"
#include "postprocess.h"
#include "rknn_api.h"
#include "preprocess.h"

int fd;

void send_xy(int serial_fd, int id, int x, int y) // TODO 解决一次看到两个物体要优先发送右侧，
{
#pragma pack(push, 1)
    typedef struct
    {
        uint8_t header;   // 帧头 0xAA
        uint8_t obj_id;   // 对象ID (0x01-0x06)
        int16_t x;        // X坐标
        int16_t y;        // Y坐标
        uint8_t checksum; // 校验和 (obj_id ^ x_low ^ x_high ^ y_low ^ y_high)
        uint8_t footer;   // 帧尾 0x55
    } SerialFrame;
#pragma pack(pop)

    // 构造二进制帧
    SerialFrame frame;
    frame.header = 0xAA;
    frame.obj_id = id; // atoi(det_result->name);
    frame.x = static_cast<int16_t>(x);
    frame.y = static_cast<int16_t>(y);
    frame.checksum = id ^ (x & 0xFF) ^ ((x >> 8) & 0xFF) ^ (y & 0xFF) ^ ((y >> 8) & 0xFF);
    frame.footer = 0x55;

    // 发送帧
    write(serial_fd, &frame, sizeof(SerialFrame));
}
// 物料编号到数组索引的映射（1→0, 3→1, 5→2）B G R
#define MAT_ID_TO_INDEX(id) ((id) == 1 ? 0 : (id) == 3 ? 1 \
                                         : (id) == 5   ? 2 \
                                                       : -1) // 无效ID返回-1
// 判断是否接近稳定点（避免微小抖动误判）
#define IS_STABLE(x, stable_x) (fabs((x) - (stable_x)) < 7)

int history[3][4];
int last_x[3], last_y[3], first_run = 1;

// 初始化历史数据
void init_history()
{
    for (int i = 0; i < 3; i++)
    {
        history[i][0] = -1; // x
        history[i][1] = -1; // y
        history[i][2] = -1; // 稳定点x（未初始化）
        history[i][3] = -1;
    }
}
int CheckObjectIsOne()
{
    int max_idx = -1;
    int max_x = -1;

    for (int i = 0; i < 3; i++)
    {
        int x = history[i][2];
        if (x > 200)
        { // 忽略 x==0 和 x==-1 以及左边的值
            if (max_idx == -1 || x > max_x)
            {
                max_x = x;
                max_idx = i;
            }
            // printf("max id is : %d", max_idx);
        }
    }

    return max_idx; // 返回 x 最大的那个点的索引，如果没有有效点返回 -1
}
// 更新数据并判断转动方向
const char update_and_judge(int serial_fd, int id, int x, int y)
{
    const char *direction = NULL;
    int idx = MAT_ID_TO_INDEX(id);
    if (id == 7 || idx == -1)
    {
        // printf("Uknow ID");
        return 0;
    }

    // 如果是第一次检测到该物料，初始化数据
    if (first_run == 1)
    {
        init_history();
        first_run = 0;
        last_x[idx] = x;
        last_y[idx] = y;
        // printf("first_run init_history %d %d", last_x[idx], last_y[idx]);
        // printf("%d last_x[0] :%d\r\n", x, last_x[0]);
        // printf("%d last_x[1] :%d\r\n", x, last_x[1]);
        // printf("%d last_x[2] :%d\r\n", x, last_x[2]);
        // printf("idx = %d", idx);
    }

    // 如果不动，视为未转动
    static int stable_count[3] = {0};
    if (IS_STABLE(x, last_x[idx]) && IS_STABLE(y, last_y[idx]))
    {
        stable_count[idx]++;
        if (stable_count[idx] > 3)
        { // 连续5帧不动则更新稳定点
            history[idx][2] = x;
            history[idx][3] = y;
            stable_count[idx] = 0;
            int stable_x = history[CheckObjectIsOne()][2];
            static char stable_str[32]; // 用于返回稳定点信息的缓冲区 可以将稳点的坐标发送出来
            snprintf(stable_str, sizeof(stable_str), "\r\n   ----Stable:%d,%d\r\n", stable_x, y);

            send_xy(serial_fd, 0x09, stable_x, y);
            printf(stable_str);
        }
    }
    else
    {
        stable_count[0] = 0;
        stable_count[1] = 0;
        stable_count[2] = 0;
    }

    if (x > last_x[idx] + 40 && x > 1)
    {
        // direction = "Right"; // 发送rotation_dir
        send_xy(serial_fd, 0x08, idx, 1);
        printf("Right >>>>>>>%d %d", x, y);
        // printf("%d last_x[0] :%d\r\n", x, last_x[0]);
        // printf("%d last_x[1] :%d\r\n", x, last_x[1]);
        // printf("%d last_x[2] :%d\r\n", x, last_x[2]);
    }
    else if (x < last_x[idx] - 40 && x > 1)
    {
        // direction = "Left "; // 发送rotation_dir
        // printf("%d %d", x, y);
        send_xy(serial_fd, 0x08, idx, 2);
        printf("left <<<<<<<%d %d", x, y);
    }
    last_x[idx] = x;
    last_y[idx] = y;
    // 更新最新坐标
    history[idx][0] = x;
    history[idx][1] = y;

    // printf(direction ? direction : "No direction"); // 不用返回ID whois_visible
    printf("\r\n");
}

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

int x, y; // the pos of object

// 发送整数的函数
void serialPutNumber(const int fd, int num)
{
    char buffer[32];                             // 定义足够大的缓冲区来存储数字字符串
    snprintf(buffer, sizeof(buffer), "%d", num); // 将整数转换为字符串
    serialPuts(fd, buffer);                      // 通过 serialPuts 发送字符串
}

// 发送浮点数的函数
void serialPutFloat(const int fd, float num)
{
    char buffer[32];                               // 定义缓冲区来存储浮点数字符串
    snprintf(buffer, sizeof(buffer), "%.2f", num); // 将浮点数转换为字符串，保留两位小数
    serialPuts(fd, buffer);                        // 通过 serialPuts 发送字符串
}

void split_hsv_channels(const cv::Mat &hsv_image, cv::Mat &h, cv::Mat &s, cv::Mat &v)
{
    std::vector<cv::Mat> hsv_channels;
    cv::split(hsv_image, hsv_channels); // 分离通道
    h = hsv_channels[0];
    s = hsv_channels[1];
    v = hsv_channels[2];
}

void applyColorMapHSV(const cv::Mat &gray, cv::Mat &color)
{
    CV_Assert(gray.type() == CV_8UC1); // 确保是单通道

    color = cv::Mat(gray.size(), CV_8UC3);

    for (int y = 0; y < gray.rows; y++)
    {
        for (int x = 0; x < gray.cols; x++)
        {
            uchar h = gray.at<uchar>(y, x); // 取灰度值作为 hue

            // 构造 HSV: hue=h, s=255, v=255
            cv::Mat hsv_pixel(1, 1, CV_8UC3, cv::Scalar(h, 255, 255));

            // 转成 BGR
            cv::Mat bgr_pixel;
            cv::cvtColor(hsv_pixel, bgr_pixel, cv::COLOR_HSV2BGR);

            color.at<cv::Vec3b>(y, x) = bgr_pixel.at<cv::Vec3b>(0, 0);
        }
    }
}

// below is line detected
void send_slope_data(std::vector<cv::Vec4i> lines, cv::Mat &roi)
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
#pragma pack(push, 1)
            struct SlopePacket
            {
                uint8_t header = 0xAA;
                uint8_t data_type = 0x07; // 0x07-斜率
                int16_t slope;            // 斜率值
                int16_t mid_y;            // 仅保留中点Y
                uint8_t checksum;
                uint8_t footer = 0x55;
            };
#pragma pack(pop)
            if (slope >= 2000)
                return;

            // 1. 计算中点
            SlopePacket packet;
            packet.mid_y = static_cast<int16_t>((y1 + y2) / 2);
            packet.slope = slope;

            // 计算校验和（data_type + mid_y + slope）
            packet.checksum = packet.data_type;
            const uint8_t *p = reinterpret_cast<const uint8_t *>(&packet.mid_y);
            for (size_t i = 0; i < sizeof(packet.mid_y) + sizeof(packet.slope); ++i)
            {
                packet.checksum ^= p[i];
            }

            // 3. 单次写入（原子操作）
            write(fd, &packet, sizeof(packet));

            // 调试输出（可选）
            printf(" Y=%d) Slope=%.2f\n", packet.mid_y, slope);
        }
    }
}

void process_frame(cv::Mat frame, cv::Scalar left_lower_hsv, cv::Scalar left_upper_hsv,
                   cv::Scalar right_lower_hsv, cv::Scalar right_upper_hsv,
                   cv::Mat kernel, std::vector<cv::Vec4i> &lines)
{
    // 获取图像的高度和宽度
    int height = frame.rows;
    int width = frame.cols;

    // 定义感兴趣区域ROI
    int x1 = width / 3 + 50;
    int y1 = height / 5;
    int x2 = 3 * width / 4 + 50;
    int y2 = 4 * height / 4 - 20;
    cv::Mat roi = frame(cv::Rect(x1, y1, x2 - x1, y2 - y1));
    /*
        cv::rectangle(frame,
                     cv::Point(x1, y1),          // 矩形左上角
                     cv::Point(x2, y2),          // 矩形右下角
                     cv::Scalar(0, 0, 255),      // 颜色（BGR格式，红色）
                     2);
     */
    // 将图像从BGR转换为HSV格式
    cv::Mat hsv_image;
    cv::cvtColor(roi, hsv_image, cv::COLOR_BGR2HSV);

    // HSV格式分离h空间，s空间
    cv::Mat h, s, v, h_colored;
    split_hsv_channels(hsv_image, h, s, v);
    // cv::normalize(h, h, 0, 255, cv::NORM_MINMAX);
    // 自适应阈值
    cv::Mat binary_img;
    cv::adaptiveThreshold(
        h, binary_img, 255,
        cv::ADAPTIVE_THRESH_GAUSSIAN_C,
        cv::THRESH_BINARY,
        23, 4);
    // cv::morphologyEx(binary_img, binary_img, cv::MORPH_OPEN,
    //                  cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
    // 5. 高斯模糊
    cv::GaussianBlur(binary_img, binary_img, cv::Size(1, 1), 0);
    // cv::imshow("binary_img", binary_img);
    // 边缘检测
    cv::Mat edges;
    cv::Canny(binary_img, edges, 70, 150);

    // 霍夫变换检测直线
    cv::HoughLinesP(edges, lines, 1, CV_PI / 720, 160, 100, 60);
    // 在图像上绘制直线(size_t i = 0; i < lines.size(); i++)
    for (size_t i = 0; i < lines.size(); i++)
    {
        cv::line(roi, cv::Point(lines[i][0], lines[i][1]), cv::Point(lines[i][2], lines[i][3]), cv::Scalar(0, 255, 0), 2);
    }
    // cv::imshow("Edges", edges);
    // cv::imshow("h", h);
    // cv::imshow("s", s);
}

// Function prototypes
static void dump_tensor_attr(rknn_tensor_attr *attr);
double __get_us(struct timeval t);
static unsigned char *load_data(FILE *fp, size_t ofst, size_t sz);
static unsigned char *load_model(const char *filename, int *model_size);
static int saveFloat(const char *file_name, float *output, int element_size);

static void dump_tensor_attr(rknn_tensor_attr *attr)
{
    std::string shape_str = attr->n_dims < 1 ? "" : std::to_string(attr->dims[0]);
    for (int i = 1; i < attr->n_dims; ++i)
    {
        shape_str += ", " + std::to_string(attr->dims[i]);
    }

    printf("  index=%d, name=%s, n_dims=%d, dims=[%s], n_elems=%d, size=%d, w_stride = %d, size_with_stride=%d, fmt=%s, "
           "type=%s, qnt_type=%s, "
           "zp=%d, scale=%f\n",
           attr->index, attr->name, attr->n_dims, shape_str.c_str(), attr->n_elems, attr->size, attr->w_stride,
           attr->size_with_stride, get_format_string(attr->fmt), get_type_string(attr->type),
           get_qnt_type_string(attr->qnt_type), attr->zp, attr->scale);
}

double __get_us(struct timeval t) { return (t.tv_sec * 1000000 + t.tv_usec); }

static unsigned char *load_data(FILE *fp, size_t ofst, size_t sz)
{
    unsigned char *data;
    int ret;

    data = NULL;

    if (NULL == fp)
    {
        return NULL;
    }

    ret = fseek(fp, ofst, SEEK_SET);
    if (ret != 0)
    {
        printf("blob seek failure.\n");
        return NULL;
    }

    data = (unsigned char *)malloc(sz);
    if (data == NULL)
    {
        printf("buffer malloc failure.\n");
        return NULL;
    }
    ret = fread(data, 1, sz, fp);
    return data;
}

static unsigned char *load_model(const char *filename, int *model_size)
{
    FILE *fp;
    unsigned char *data;

    fp = fopen(filename, "rb");
    if (NULL == fp)
    {
        printf("Open file %s failed.\n", filename);
        return NULL;
    }

    fseek(fp, 0, SEEK_END);
    int size = ftell(fp);

    data = load_data(fp, 0, size);

    fclose(fp);

    *model_size = size;
    return data;
}

static int saveFloat(const char *file_name, float *output, int element_size)
{
    FILE *fp;
    fp = fopen(file_name, "w");
    for (int i = 0; i < element_size; i++)
    {
        fprintf(fp, "%.6f\n", output[i]);
    }
    fclose(fp);
    return 0;
}

// 串口发送协议
int send_serial_data(int fd, const char *data)
{
    if (write(fd, data, strlen(data)) < 0)
    {
        perror("Failed to send serial data");
        return -1;
    }

    return 0;
}
// 定义 run_inference 函数

void run_inference4SideVideo(rknn_context ctx, rknn_input_output_num io_num, rknn_tensor_attr *output_attrs, cv::Mat &img, int width, int height, int channel, float box_conf_threshold, float nms_threshold, int fd, int flag)
{
    // Convert to RGB
    cv::cvtColor(img, img, cv::COLOR_BGR2RGB);

    // Resize image if needed
    cv::Mat resized_img;
    cv::Size target_size(width, height);
    float scale_w = (float)target_size.width / img.cols;
    float scale_h = (float)target_size.height / img.rows;
    float min_scale = std::min(scale_w, scale_h);
    BOX_RECT pads;
    memset(&pads, 0, sizeof(BOX_RECT));
    letterbox(img, resized_img, pads, min_scale, target_size);

    // Set input data
    rknn_input inputs[1];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].size = width * height * channel;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].pass_through = 0;
    inputs[0].buf = resized_img.data;

    struct timeval start_time, stop_time;
    gettimeofday(&start_time, NULL);

    // Set inputs and run inference
    rknn_inputs_set(ctx, io_num.n_input, inputs);
    rknn_output outputs[io_num.n_output];
    memset(outputs, 0, sizeof(outputs));
    for (int i = 0; i < io_num.n_output; i++)
    {
        outputs[i].want_float = 0;
    }

    int ret = rknn_run(ctx, NULL);
    ret = rknn_outputs_get(ctx, io_num.n_output, outputs, NULL);
    gettimeofday(&stop_time, NULL);
    // printf("Inference time: %f ms\n", (__get_us(stop_time) - __get_us(start_time)) / 1000);

    // Post-process
    detect_result_group_t detect_result_group;
    std::vector<float> out_scales;
    std::vector<int32_t> out_zps;
    for (int i = 0; i < io_num.n_output; ++i)
    {
        out_scales.push_back(output_attrs[i].scale);
        out_zps.push_back(output_attrs[i].zp);
    }

    post_process((int8_t *)outputs[0].buf, (int8_t *)outputs[1].buf, (int8_t *)outputs[2].buf, height, width, box_conf_threshold, nms_threshold, pads, min_scale, min_scale, out_zps, out_scales, &detect_result_group);
    cv::cvtColor(img, img, cv::COLOR_RGB2BGR);
    // Draw results
    for (int i = 0; i < detect_result_group.count; i++)
    {
        detect_result_t *det_result = &(detect_result_group.results[i]);
        char text[256];
        sprintf(text, "%s %.1f%%", det_result->name, det_result->prop * 100);
        // printf("Detected Object: %s\n", text);

        int x1 = det_result->box.left;
        int y1 = det_result->box.top;
        int x2 = det_result->box.right;
        int y2 = det_result->box.bottom;
        int x = (x1 + x2) / 2;
        int y = (y1 + y2) / 2;
        cv::rectangle(img, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 0, 255), 3);
        cv::putText(img, text, cv::Point(x1, y1 + 12), cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255));

        // 打印矩形框坐标和中心坐标
        // printf("Bounding Box: left=%d, top=%d, right=%d, bottom=%d\n", x1, y1, x2, y2);
        // printf("Center: x=%d, y=%d\n\n", x, y);
        // printf("   ");

#pragma pack(push, 1)
        typedef struct
        {
            uint8_t header;   // 帧头 0xAA
            uint8_t obj_id;   // 对象ID (0x01-0x06)
            int16_t x;        // X坐标
            int16_t y;        // Y坐标
            uint8_t checksum; // 校验和 (obj_id ^ x_low ^ x_high ^ y_low ^ y_high)
            uint8_t footer;   // 帧尾 0x55
        } SerialFrame;
#pragma pack(pop)
        if (y <= 6)
            continue;

        uint8_t obj_id = 0;
        if (strcmp(det_result->name, "1") == 0 && (flag == 'r' || flag == 'F'))
            obj_id = 0x01;
        else if (strcmp(det_result->name, "2") == 0 && (flag == 'r' || flag == 'F'))
            obj_id = 0x02;
        else if (strcmp(det_result->name, "3") == 0 && (flag == 'g' || flag == 'F'))
            obj_id = 0x03;
        else if (strcmp(det_result->name, "4") == 0 && (flag == 'g' || flag == 'F'))
            obj_id = 0x04;
        else if (strcmp(det_result->name, "5") == 0 && (flag == 'b' || flag == 'F'))
            obj_id = 0x05;
        else if (strcmp(det_result->name, "6") == 0 && (flag == 'b' || flag == 'F'))
            obj_id = 0x06;
        else
            continue;

        // 构造二进制帧
        SerialFrame frame;
        frame.header = 0xAA;
        frame.obj_id = obj_id;
        frame.x = static_cast<int16_t>(x);
        frame.y = static_cast<int16_t>(y);
        frame.checksum = obj_id ^ (x & 0xFF) ^ ((x >> 8) & 0xFF) ^ (y & 0xFF) ^ ((y >> 8) & 0xFF);
        frame.footer = 0x55;

        // 发送帧
        write(fd, &frame, sizeof(SerialFrame));
        printf("Sent: ID=0x%02X, X=%d, Y=%d\n", obj_id, x, y);
    }

    // Release RKNN outputs
    rknn_outputs_release(ctx, io_num.n_output, outputs);

    // Free the resized image memory
    resized_img.release();
}

void run_inference(rknn_context ctx, rknn_input_output_num io_num, rknn_tensor_attr *output_attrs, cv::Mat &img, int width, int height, int channel, float box_conf_threshold, float nms_threshold, int fd, int flag)
{
    // Convert to RGB
    cv::cvtColor(img, img, cv::COLOR_BGR2RGB);

    // Resize image if needed
    cv::Mat resized_img;
    cv::Size target_size(width, height);
    float scale_w = (float)target_size.width / img.cols;
    float scale_h = (float)target_size.height / img.rows;
    float min_scale = std::min(scale_w, scale_h);
    BOX_RECT pads;
    memset(&pads, 0, sizeof(BOX_RECT));
    letterbox(img, resized_img, pads, min_scale, target_size);

    // Set input data
    rknn_input inputs[1];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].size = width * height * channel;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].pass_through = 0;
    inputs[0].buf = resized_img.data;

    struct timeval start_time, stop_time;
    gettimeofday(&start_time, NULL);

    // Set inputs and run inference
    rknn_inputs_set(ctx, io_num.n_input, inputs);
    rknn_output outputs[io_num.n_output];
    memset(outputs, 0, sizeof(outputs));
    for (int i = 0; i < io_num.n_output; i++)
    {
        outputs[i].want_float = 0;
    }

    int ret = rknn_run(ctx, NULL);
    ret = rknn_outputs_get(ctx, io_num.n_output, outputs, NULL);
    gettimeofday(&stop_time, NULL);
    // printf("Inference time: %f ms\n", (__get_us(stop_time) - __get_us(start_time)) / 1000);

    // Post-process
    detect_result_group_t detect_result_group;
    std::vector<float> out_scales;
    std::vector<int32_t> out_zps;
    for (int i = 0; i < io_num.n_output; ++i)
    {
        out_scales.push_back(output_attrs[i].scale);
        out_zps.push_back(output_attrs[i].zp);
    }

    post_process((int8_t *)outputs[0].buf, (int8_t *)outputs[1].buf, (int8_t *)outputs[2].buf, height, width, box_conf_threshold, nms_threshold, pads, min_scale, min_scale, out_zps, out_scales, &detect_result_group);
    cv::cvtColor(img, img, cv::COLOR_RGB2BGR);

#pragma pack(push, 1)
    typedef struct
    {
        uint8_t header;   // 帧头 0xAA
        uint8_t obj_id;   // 对象ID (0x01-0x06)
        int16_t x;        // X坐标
        int16_t y;        // Y坐标
        uint8_t checksum; // 校验和 (obj_id ^ x_low ^ x_high ^ y_low ^ y_high)
        uint8_t footer;   // 帧尾 0x55
    } SerialFrame;
#pragma pack(pop)

    // Draw results
    for (int i = 0; i < detect_result_group.count; i++)
    {
        detect_result_t *det_result = &(detect_result_group.results[i]);
        char text[256];
        sprintf(text, "%s %.1f%%", det_result->name, det_result->prop * 100);
        // printf("Detected Object: %s\n", text);

        int x1 = det_result->box.left;
        int y1 = det_result->box.top;
        int x2 = det_result->box.right;
        int y2 = det_result->box.bottom;
        int x = (x1 + x2) / 2;
        int y = (y1 + y2) / 2;
        cv::rectangle(img, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 0, 255), 3);
        cv::putText(img, text, cv::Point(x1, y1 + 12), cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255));
        if (flag == 'l')
        {

            update_and_judge(fd, atoi(det_result->name), x, y);
            // printf("物料 %d: (%d, %d)  ", atoi(det_result->name), x, y);
        }
        if (y <= 6)
            continue;

        uint8_t obj_id = 0;
        if (strcmp(det_result->name, "1") == 0 && (flag == 'R' || flag == 'A' || flag == 'l'))
            obj_id = 0x01;
        else if (strcmp(det_result->name, "2") == 0 && (flag == 'R' || flag == 'A' || flag == 'l'))
            obj_id = 0x02;
        else if (strcmp(det_result->name, "3") == 0 && (flag == 'G' || flag == 'A' || flag == 'l'))
            obj_id = 0x03;
        else if (strcmp(det_result->name, "4") == 0 && (flag == 'G' || flag == 'A' || flag == 'l'))
            obj_id = 0x04;
        else if (strcmp(det_result->name, "5") == 0 && (flag == 'B' || flag == 'A' || flag == 'l'))
            obj_id = 0x05;
        else if (strcmp(det_result->name, "6") == 0 && (flag == 'B' || flag == 'A' || flag == 'l'))
            obj_id = 0x06;
        else
            continue;

        // 构造二进制帧
        SerialFrame frame;
        frame.header = 0xAA;
        frame.obj_id = obj_id;
        frame.x = static_cast<int16_t>(x);
        frame.y = static_cast<int16_t>(y);
        frame.checksum = obj_id ^ (x & 0xFF) ^ ((x >> 8) & 0xFF) ^ (y & 0xFF) ^ ((y >> 8) & 0xFF);
        frame.footer = 0x55;

        // 发送帧
        write(fd, &frame, sizeof(SerialFrame));
        printf("Sent: ID=0x%02X, X=%d, Y=%d\n", obj_id, x, y);
    }

    // Release RKNN outputs
    rknn_outputs_release(ctx, io_num.n_output, outputs);

    // Free the resized image memory
    resized_img.release();
}

int main(int argc, char *argv[])
{
    uart_init();
    char flag = 0;
    if (argc > 1)
    {
        flag = argv[1][0]; // 假设你传了一个字符参数
        // (void)ch; // 强制标记“使用过”，防止未使用警告
    }
    // for object----------------------------------------------------------------------------------------------
    int ret;
    rknn_context ctx;
    int img_width = 0;
    int img_height = 0;
    int img_channel = 0;
    const float nms_threshold = NMS_THRESH;
    const float box_conf_threshold = BOX_THRESH;
    struct timeval start_time, stop_time;

    const char *model_name = "/home/orangepi/rknn-cpp-Multithreading-main/model/RK3588/yolov5s.rknn";

    printf("Loading model...\n");
    int model_data_size = 0;
    unsigned char *model_data = load_model(model_name, &model_data_size);
    ret = rknn_init(&ctx, model_data, model_data_size, 0, NULL);
    if (ret < 0)
    {
        printf("rknn_init error ret=%d\n", ret);
        return -1;
    }

    rknn_input_output_num io_num;
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret < 0)
    {
        printf("rknn_query error ret=%d\n", ret);
        return -1;
    }

    rknn_tensor_attr input_attrs[io_num.n_input];
    memset(input_attrs, 0, sizeof(input_attrs));
    for (int i = 0; i < io_num.n_input; i++)
    {
        input_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret < 0)
        {
            printf("rknn_query error ret=%d\n", ret);
            return -1;
        }
        dump_tensor_attr(&(input_attrs[i]));
    }

    rknn_tensor_attr output_attrs[io_num.n_output];
    memset(output_attrs, 0, sizeof(output_attrs));
    for (int i = 0; i < io_num.n_output; i++)
    {
        output_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
        dump_tensor_attr(&(output_attrs[i]));
    }

    int channel = 3;
    int width = 0;
    int height = 0;
    if (input_attrs[0].fmt == RKNN_TENSOR_NCHW)
    {
        channel = input_attrs[0].dims[1];
        height = input_attrs[0].dims[2];
        width = input_attrs[0].dims[3];
    }
    else
    {
        height = input_attrs[0].dims[1];
        width = input_attrs[0].dims[2];
        channel = input_attrs[0].dims[3];
    }

    rknn_input inputs[1];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].size = width * height * channel;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].pass_through = 0;
    // for object----------------------------------------------------------------------------------------------

    // for lines----------------------------------------------------------------------------------------------// 初始化摄像头

    cv::VideoCapture cap(2); // //object 2
    if (!cap.isOpened())
    {
        std::cerr << "无法打开摄像头object 2" << std::endl;
        return -1;
    }

    cv::VideoCapture cap1(0); // //line 0
    if (!cap1.isOpened())
    {
        std::cerr << "无法打开摄像头line 0" << std::endl;
        return -1;
    }
    // 定义HSV颜色范围
    cv::Scalar left_lower_hsv(40, 0, 100);
    cv::Scalar left_upper_hsv(100, 100, 255);
    cv::Scalar right_lower_hsv(100, 10, 50);
    cv::Scalar right_upper_hsv(135, 80, 200);

    // 定义结构元素
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2, 2));

    // 主循环
    cv::Mat img;   // object
    cv::Mat frame; // line
    cv::Mat SideVideo4ObjectDetect;
    // flag='g';
    while (true)
    {

        // cap1 >> frame; // 读取摄像头帧//line
        // if (frame.empty())
        // {
        //     std::cerr << "Error: Unable to capture frame cap1\n";
        //     break;
        // }

        // cap1 >> SideVideo4ObjectDetect; // 读取摄像头帧SideVideo4ObjectDetect
        // if (SideVideo4ObjectDetect.empty())
        // {
        //     std::cerr << "Error: Unable to capture SideVideo4ObjectDetect cap1\n";
        //     break;
        // }

        // cap >> img; // object
        // if (img.empty())
        // {
        //     printf("Empty frame\n");
        //     break;
        // }

        if (serialDataAvail(fd))
        {
            flag = serialGetchar(fd);
            printf("flag is : %c", flag);
        }

        if (flag == 'a')
        {                  // for line
            cap1 >> frame; // 读取摄像头帧//line
            if (frame.empty())
            {
                std::cerr << "Error: Unable to capture frame cap1\n";
                break;
            }
            std::vector<cv::Vec4i> lines; // 在每次循环中定义 lines 以避免未定义行为
            process_frame(frame, left_lower_hsv, left_upper_hsv, right_lower_hsv, right_upper_hsv, kernel, lines);
            if (!lines.empty())
            { // 确保 lines 不为空

                send_slope_data(lines, frame);
            }
        }
        if (flag == 'R' || flag == 'G' || flag == 'B' || flag == 'A' || flag == 'l')
        {
            cap >> img; // object
            if (img.empty())
            {
                printf("Empty frame\n");
                break;
            }
            run_inference(ctx, io_num, output_attrs, img, width, height, channel, box_conf_threshold, nms_threshold, fd, flag);
        }
        if (flag == 'r' || flag == 'g' || flag == 'b' || flag == 'F')
        {
            std::cout << "side video\n";
            cap1 >> SideVideo4ObjectDetect; // 读取摄像头帧SideVideo4ObjectDetect
            if (SideVideo4ObjectDetect.empty())
            {
                std::cerr << "Error: Unable to capture SideVideo4ObjectDetect cap1\n";
                break;
            }
            run_inference4SideVideo(ctx, io_num, output_attrs, SideVideo4ObjectDetect, width, height, channel, box_conf_threshold, nms_threshold, fd, flag);
        }

        if (flag == 'c')
        {
            first_run = 1;
            flag = 0;
        }
        // 显示结果
        // cv::imshow("Lines", frame);
        // cv::imshow("img", img);
        // cv::imshow("SideVideo4ObjectDetect", SideVideo4ObjectDetect);
        // 按下 'q' 键退出
        if (cv::waitKey(30) == 'q')
        {
            break;
        }
    }

    // Cleanup
    cap.release();
    rknn_destroy(ctx);
    cv::destroyAllWindows();
    free(model_data);
    deinitPostProcess(); // Release post-process resources

    serialClose(fd); // 使用 wiringPi 关闭串口

    return 0;
}
