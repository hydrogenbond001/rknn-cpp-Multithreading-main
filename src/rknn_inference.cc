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
#include "rknn_inference.h"
#include <opencv2/opencv.hpp>
#include "RgaUtils.h"
#include "postprocess.h"
#include "rknn_api.h"
#include "preprocess.h"

void dump_tensor_attr(rknn_tensor_attr *attr)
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

unsigned char *load_data(FILE *fp, size_t ofst, size_t sz)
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

unsigned char *load_model(const char *filename, int *model_size)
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

int send_serial_data(int fd, const char *data)
{
    if (write(fd, data, strlen(data)) < 0)
    {
        perror("Failed to send serial data");
        return -1;
    }

    return 0;
}

cv::Mat run_inference4SideVideo(rknn_context ctx, rknn_input_output_num io_num,
                                rknn_tensor_attr *output_attrs, cv::Mat &img, int width,
                                int height, int channel, float box_conf_threshold,
                                float nms_threshold, int fd, int flag)
{
    if (img.empty())
    {
        std::cerr << "Error: run_inference4SideVideo Input image is empty!" << std::endl;
        return cv::Mat();
    }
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
    printf("side video Inference time: %f ms\n", (__get_us(stop_time) - __get_us(start_time)) / 1000);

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

        // printf("Bounding Box: left=%d, top=%d, right=%d, bottom=%d\n", x1, y1, x2, y2);
        // printf("Center: x=%d, y=%d\n\n", x, y);
        // printf("   ");
        if (y > 60)
        {
            if (strcmp(det_result->name, "1") == 0 && (flag == 'r' || flag == 'F'))
            { // blue

                printf("1  ");
                printf("Center: x=%d, y=%d\n", x, y);
                // printf("Detected Object: %s\n", text);
                unsigned char start_byte1 = 0x01;
                write(fd, &start_byte1, 1);

                char obj1[32];
                snprintf(obj1, sizeof(obj1), "%d   %d\n", x, y);
                write(fd, obj1, strlen(obj1));
                usleep(1000);

                unsigned char end_byte1 = 0xFE;
                write(fd, &end_byte1, 1);
                usleep(40000);
            }
            else if (strcmp(det_result->name, "2") == 0 && (flag == 'r' || flag == 'F'))
            {

                printf("2  ");
                printf("Center: x=%d, y=%d\n\n", x, y);
                // printf("Detected Object: %s\n", text);

                unsigned char start_byte2 = 0x02;
                write(fd, &start_byte2, 1);
                usleep(1000);

                char obj2[32];
                snprintf(obj2, sizeof(obj2), "%d   %d\n", x, y);
                write(fd, obj2, strlen(obj2));

                unsigned char end_byte2 = 0xFE;
                write(fd, &end_byte2, 1);
                usleep(40000);
            }
            else if (strcmp(det_result->name, "3") == 0 && (flag == 'g' || flag == 'F'))
            { // green

                printf("3  ");
                printf("Center: x=%d, y=%d\n\n", x, y);
                // printf("Detected Object: %s\n", text);
                unsigned char start_byte3 = 0x03;
                write(fd, &start_byte3, 1);
                usleep(1000);

                char obj3[32];
                snprintf(obj3, sizeof(obj3), "%d   %d\n", x, y);
                write(fd, obj3, strlen(obj3));

                unsigned char end_byte3 = 0xFE;
                write(fd, &end_byte3, 1);
                usleep(40000);
            }
            else if (strcmp(det_result->name, "4") == 0 && (flag == 'g' || flag == 'F'))
            {

                printf("4  ");
                printf("Center: x=%d, y=%d\n\n", x, y);
                // printf("Detected Object: %s\n", text);
                unsigned char start_byte4 = 0x04;
                write(fd, &start_byte4, 1);
                usleep(1000);

                char obj4[32];
                snprintf(obj4, sizeof(obj4), "%d   %d\n", x, y);
                write(fd, obj4, strlen(obj4));

                unsigned char end_byte4 = 0xFE;
                write(fd, &end_byte4, 1);
                usleep(40000);
            }
            else if (strcmp(det_result->name, "5") == 0 && (flag == 'b' || flag == 'F'))
            { // red

                printf("5  ");
                printf("Center: x=%d, y=%d\n\n", x, y);
                // printf("Detected Object: %s\n", text);
                unsigned char start_byte5 = 0x05;
                write(fd, &start_byte5, 1);
                usleep(1000);

                char obj5[32];
                snprintf(obj5, sizeof(obj5), "%d   %d\n", x, y);
                write(fd, obj5, strlen(obj5));

                unsigned char end_byte5 = 0xFE;
                write(fd, &end_byte5, 1);
                usleep(40000);
            }
            else if (strcmp(det_result->name, "6") == 0 && (flag == 'b' || flag == 'F'))
            {

                printf("6  ");
                printf("Center: x=%d, y=%d\n\n", x, y);
                // printf("Detected Object: %s\n", text);
                unsigned char start_byte6 = 0x06;
                write(fd, &start_byte6, 1);
                usleep(1000);

                //
                char obj6[32];
                snprintf(obj6, sizeof(obj6), "%d   %d\n", x, y);
                write(fd, obj6, strlen(obj6));
                usleep(1000);

                // ���ͽ����ֽ�
                unsigned char end_byte6 = 0xFE;
                write(fd, &end_byte6, 1);
                usleep(40000);
            }
        }
        else
        {
        }
    }

    // Release RKNN outputs
    rknn_outputs_release(ctx, io_num.n_output, outputs);

    // Free the resized image memory
    resized_img.release();
    return img;
}

cv::Mat run_inference(rknn_context ctx, rknn_input_output_num io_num,
                      rknn_tensor_attr *output_attrs, cv::Mat &img, int width,
                      int height, int channel, float box_conf_threshold,
                      float nms_threshold, int fd, int flag)
{
    if (img.empty())
    {
        std::cerr << "Error: Input image is empty!" << std::endl;
        return cv::Mat();
    }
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
    printf("main thread Inference time: %f ms\n", (__get_us(stop_time) - __get_us(start_time)) / 1000);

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

        // printf("Bounding Box: left=%d, top=%d, right=%d, bottom=%d\n", x1, y1, x2, y2);
        // printf("Center: x=%d, y=%d\n\n", x, y);
        // printf("   ");
        if (y > 60)
        {
            if (strcmp(det_result->name, "1") == 0 && (flag == 'R' || flag == 'A'))
            { // blue

                printf("1  ");
                printf("Center: x=%d, y=%d\n\n", x, y);
                // printf("Detected Object: %s\n", text);
                unsigned char start_byte1 = 0x01;
                write(fd, &start_byte1, 1);

                char obj1[32];
                snprintf(obj1, sizeof(obj1), "%d   %d\n", x, y);
                write(fd, obj1, strlen(obj1));
                usleep(1000);

                unsigned char end_byte1 = 0xFE;
                write(fd, &end_byte1, 1);
                usleep(40000);
            }
            else if (strcmp(det_result->name, "2") == 0 && (flag == 'R' || flag == 'A'))
            {

                printf("2  ");
                printf("Center: x=%d, y=%d\n\n", x, y);
                // printf("Detected Object: %s\n", text);
                unsigned char start_byte2 = 0x02;
                write(fd, &start_byte2, 1);
                usleep(1000);

                //
                char obj2[32];
                snprintf(obj2, sizeof(obj2), "%d   %d\n", x, y);
                write(fd, obj2, strlen(obj2));

                // ���ͽ����ֽ�
                unsigned char end_byte2 = 0xFE;
                write(fd, &end_byte2, 1);
                usleep(40000);
            }
            else if (strcmp(det_result->name, "3") == 0 && (flag == 'G' || flag == 'A'))
            { // green

                printf("3  ");
                printf("Center: x=%d, y=%d\n\n", x, y);
                // printf("Detected Object: %s\n", text);
                unsigned char start_byte3 = 0x03;
                write(fd, &start_byte3, 1);
                usleep(1000);

                char obj3[32];
                snprintf(obj3, sizeof(obj3), "%d   %d\n", x, y);
                write(fd, obj3, strlen(obj3));

                unsigned char end_byte3 = 0xFE;
                write(fd, &end_byte3, 1);
                usleep(40000);
            }
            else if (strcmp(det_result->name, "4") == 0 && (flag == 'G' || flag == 'A'))
            {

                printf("4  ");
                printf("Center: x=%d, y=%d\n\n", x, y);
                // printf("Detected Object: %s\n", text);
                unsigned char start_byte4 = 0x04;
                write(fd, &start_byte4, 1);
                usleep(1000);

                char obj4[32];
                snprintf(obj4, sizeof(obj4), "%d   %d\n", x, y);
                write(fd, obj4, strlen(obj4));

                unsigned char end_byte4 = 0xFE;
                write(fd, &end_byte4, 1);
                usleep(40000);
            }
            else if (strcmp(det_result->name, "5") == 0 && (flag == 'B' || flag == 'A'))
            { // red

                printf("5  ");
                printf("Center: x=%d, y=%d\n\n", x, y);
                // printf("Detected Object: %s\n", text);
                unsigned char start_byte5 = 0x05;
                write(fd, &start_byte5, 1);
                usleep(1000);

                //
                char obj5[32];
                snprintf(obj5, sizeof(obj5), "%d   %d\n", x, y);
                write(fd, obj5, strlen(obj5));

                unsigned char end_byte5 = 0xFE;
                write(fd, &end_byte5, 1);
                usleep(40000);
            }
            else if (strcmp(det_result->name, "6") == 0 && (flag == 'B' || flag == 'A'))
            {

                printf("6  ");
                printf("Center: x=%d, y=%d\n\n", x, y);
                // printf("Detected Object: %s\n", text);
                unsigned char start_byte6 = 0x06;
                write(fd, &start_byte6, 1);
                usleep(1000);

                char obj6[32];
                snprintf(obj6, sizeof(obj6), "%d   %d\n", x, y);
                write(fd, obj6, strlen(obj6));
                usleep(1000);

                unsigned char end_byte6 = 0xFE;
                write(fd, &end_byte6, 1);
                usleep(40000);
            }
        }
        else
        {
        }
    }
    // cv::imshow("main_camera", img);
    // Release RKNN outputs
    rknn_outputs_release(ctx, io_num.n_output, outputs);

    // Free the resized image memory
    resized_img.release();
    return img;
}
