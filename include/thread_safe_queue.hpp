#pragma once
#include <queue>
#include <mutex>
#include <condition_variable>
#include <optional>
#include <chrono>

template <typename T>
class ThreadSafeQueue {
private:
    std::queue<T> queue_;
    std::mutex mutex_;
    std::condition_variable cond_;
    size_t max_size_;

public:
    ThreadSafeQueue(size_t max_size = 10) : max_size_(max_size) {}

    bool push(const T& item) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (queue_.size() >= max_size_) {
            queue_.pop(); // Non-blocking full check
        }
        queue_.push(item);
        cond_.notify_one();
        return true;
    }

	bool push(T&& item) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (queue_.size() >= max_size_) {
            queue_.pop(); // Non-blocking full check
        }
        queue_.push(std::move(item));
        cond_.notify_one();
        return true;
    }

    std::optional<T> pop(int timeout_ms = 100) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (cond_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this]() { return !queue_.empty(); })) {
            T item = queue_.front();
            queue_.pop();
            return item;
        }
        return std::nullopt; // Timeout
    }

    size_t size() {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size();
    }
};