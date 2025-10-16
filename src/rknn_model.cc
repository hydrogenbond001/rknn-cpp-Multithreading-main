// rknn_model.cpp
#include "rknn_model.h"
#include <fstream>
#include <stdexcept>

RKNNModel::RKNNModel() : ctx_(0) {}

RKNNModel::~RKNNModel()
{
    if (ctx_ != 0)
    {
        rknn_destroy(ctx_);
    }
}

bool RKNNModel::init(const std::string &model_path)
{
    unsigned char *model_data = nullptr;
    int model_size = 0;

    if (!load_model(model_path, &model_data, &model_size))
    {
        return false;
    }

    int ret = rknn_init(&ctx_, model_data, model_size, 0, nullptr);
    free(model_data); // 释放模型数据
    if (ret < 0)
    {
        fprintf(stderr, "rknn_init failed! ret=%d\n", ret);
        return false;
    }

    // 查询输入输出数量
    ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num_, sizeof(io_num_));
    if (ret < 0)
    {
        fprintf(stderr, "rknn_query IO num failed! ret=%d\n", ret);
        return false;
    }

    // 查询输入属性
    input_attrs_.resize(io_num_.n_input);
    for (int i = 0; i < io_num_.n_input; i++)
    {
        input_attrs_[i].index = i;
        ret = rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input_attrs_[i], sizeof(rknn_tensor_attr));
        if (ret < 0)
        {
            fprintf(stderr, "rknn_query input attr failed! ret=%d\n", ret);
            return false;
        }
    }

    // 查询输出属性
    output_attrs_.resize(io_num_.n_output);
    for (int i = 0; i < io_num_.n_output; i++)
    {
        output_attrs_[i].index = i;
        ret = rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &output_attrs_[i], sizeof(rknn_tensor_attr));
        if (ret < 0)
        {
            fprintf(stderr, "rknn_query output attr failed! ret=%d\n", ret);
            return false;
        }
    }

    return true;
}

bool RKNNModel::load_model(const std::string &path, unsigned char **model_data, int *data_size)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        fprintf(stderr, "Failed to open model file: %s\n", path.c_str());
        return false;
    }

    file.seekg(0, std::ios::end);
    *data_size = file.tellg();
    file.seekg(0, std::ios::beg);

    *model_data = (unsigned char *)malloc(*data_size);
    if (!*model_data)
    {
        fprintf(stderr, "Failed to allocate memory for model data\n");
        return false;
    }

    file.read((char *)*model_data, *data_size);
    file.close();
    return true;
}

// 其他成员函数实现...
const rknn_tensor_attr &RKNNModel::get_input_attr(int index) const
{
    return input_attrs_[index];
}

int RKNNModel::get_input_width() const
{
    return input_attrs_[0].dims[2]; // NHWC格式
}

int RKNNModel::get_input_height() const
{
    return input_attrs_[0].dims[1];
}

int RKNNModel::get_input_channels() const
{
    return input_attrs_[0].dims[3];
}
