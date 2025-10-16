#ifndef FRAME_BUFFER_H
#define FRAME_BUFFER_H

#include <queue>
#include <mutex>
#include <condition_variable>
#include <opencv2/opencv.hpp>
#include <chrono>

class FrameBuffer
{
public:
    struct FrameData
    {
        cv::Mat frame;
        std::chrono::system_clock::time_point timestamp;

        FrameData(const cv::Mat &frm) : frame(frm.clone()), timestamp(std::chrono::system_clock::now()) {}
    };

    FrameBuffer(size_t max_size = 10) : max_size_(max_size) {}

    void addFrame(const cv::Mat &frame)
    {
        std::unique_lock<std::mutex> lock(mtx_);
        cv_.wait(lock, [this]()
                 { return buffer_.size() < max_size_; });

        buffer_.emplace(frame);
        cv_.notify_all();
    }

    FrameData getFrame()
    {
        std::unique_lock<std::mutex> lock(mtx_);
        cv_.wait(lock, [this]()
                 { return !buffer_.empty(); });

        FrameData data = std::move(buffer_.front());
        buffer_.pop();
        cv_.notify_all();
        return data;
    }

    size_t size() const
    {
        std::lock_guard<std::mutex> lock(mtx_);
        return buffer_.size();
    }

private:
    std::queue<FrameData> buffer_;
    mutable std::mutex mtx_;
    std::condition_variable cv_;
    const size_t max_size_;
};

#endif // FRAME_BUFFER_H