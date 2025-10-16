// rknn_model.h
#pragma once
#include <rknn_api.h>
#include <vector>
#include <string>
#include <opencv2/opencv.hpp>

class RKNNModel
{
public:
    RKNNModel();
    ~RKNNModel();

    // 初始化模型
    bool init(const std::string &model_path);

    // 获取输入/输出属性
    const rknn_tensor_attr &get_input_attr(int index = 0) const;
    // const rknn_tensor_attr &get_output_attr(int index = 0) const;

    // 获取模型参数
    int get_input_width() const;
    int get_input_height() const;
    int get_input_channels() const;
    // 执行推理
    bool infer(const cv::Mat &input, std::vector<float> &outputs);

    // 其他工具函数...
    // rknn_context get_context() const { return ctx_; }
    rknn_context *get_context_ptr() { return &ctx_; } // 返回指针
    rknn_input_output_num get_io_num() const { return io_num_; }
    const std::vector<rknn_tensor_attr>& get_output_attrs() const { return output_attrs_; }

private:
    rknn_context ctx_;
    rknn_input_output_num io_num_;
    std::vector<rknn_tensor_attr> input_attrs_;
    std::vector<rknn_tensor_attr> output_attrs_;
    bool load_model(const std::string &path, unsigned char **model_data, int *data_size);
};