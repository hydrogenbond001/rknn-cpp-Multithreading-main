#ifndef RKNN_INFERENCE_H
#define RKNN_INFERENCE_H

#include <rknn_api.h>
#include <opencv2/core/core.hpp>

void dump_tensor_attr(rknn_tensor_attr *attr);
double __get_us(struct timeval t);
unsigned char *load_data(FILE *fp, size_t ofst, size_t sz);
unsigned char *load_model(const char *filename, int *model_size);
static int saveFloat(const char *file_name, float *output, int element_size);
cv::Mat run_inference4SideVideo(rknn_context ctx, rknn_input_output_num io_num, rknn_tensor_attr *output_attrs, cv::Mat &img, int width, int height, int channel, float box_conf_threshold, float nms_threshold, int fd, int flag);
cv::Mat run_inference(rknn_context ctx, rknn_input_output_num io_num, rknn_tensor_attr *output_attrs, cv::Mat &img, int width, int height, int channel, float box_conf_threshold, float nms_threshold, int fd, int flag);

void *main_camera_reader_thread(void *arg);
void *side_camera_reader_thread(void *arg);
void *main_camera_processing_thread(void *arg);
void *side_camera_processing_thread(void *arg);
void *line_detection_thread(void *arg);
void *uart_listener_thread(void *arg);

#endif // RKNN_INFERENCE_H
