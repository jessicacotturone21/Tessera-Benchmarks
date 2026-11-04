#include "Vec.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

Vec::Vec() : data_(nullptr), size_(0), cap_(0) {}

Vec::Vec(const int *xs, long n)
    : data_(static_cast<int *>(std::malloc(sizeof(int) * (n ? n : 1)))),
      size_(n), cap_(n) {
  if (!data_)
    std::abort();
  std::memcpy(data_, xs, sizeof(int) * n);
}

Vec::~Vec() { std::free(data_); }

void Vec::deduplicate() {
  std::sort(data_, data_ + size_);
  size_ = std::unique(data_, data_ + size_) - data_;
}

void Vec::remove_if(bool (*pred)(int)) {
  size_ = std::remove_if(data_, data_ + size_, pred) - data_;
}

void Vec::push_back(int x) {
  if (size_ == cap_) {
    cap_ = cap_ ? 2 * cap_ : 8;
    data_ = static_cast<int *>(std::realloc(data_, sizeof(int) * cap_));
    if (!data_)
      std::abort();
  }
  data_[size_++] = x;
}

void Vec::set(long i, int x) { data_[i] = x; }

long Vec::size() const { return size_; }

int Vec::get_element(int index) { return data_[index]; }

bool Vec::contains(int x) {
  for (long i = 0; i < size_; i++)
    if (data_[i] == x)
      return true;
  return false;
}

bool Vec::binary_search(int x) {
  return std::binary_search(data_, data_ + size_, x);
}
