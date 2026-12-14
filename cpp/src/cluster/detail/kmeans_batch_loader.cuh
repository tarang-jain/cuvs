/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <cuda/memory_resource>
#include <rmm/device_uvector.hpp>

#include <cuda/stream>

#include <cuda_runtime_api.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cuvs::cluster::kmeans::detail {

class kmeans_batch_descriptor {
 public:
  kmeans_batch_descriptor(std::size_t size, std::size_t offset, std::size_t partition)
    : size_(size), offset_(offset), partition_(partition)
  {
  }

  [[nodiscard]] auto size() const noexcept -> std::size_t { return size_; }
  [[nodiscard]] auto offset() const noexcept -> std::size_t { return offset_; }
  [[nodiscard]] auto partition() const noexcept -> std::size_t { return partition_; }

 private:
  std::size_t size_;
  std::size_t offset_;
  std::size_t partition_;
};

template <typename InputView>
struct kmeans_batch_source {
  InputView input;
  kmeans_batch_descriptor descriptor;
};

/** A contiguous KMeans input batch accessible from the main CUDA stream. */
template <typename DataT>
class kmeans_batch {
 public:
  [[nodiscard]] auto data() const noexcept -> DataT const* { return data_; }
  [[nodiscard]] auto descriptor() const noexcept -> kmeans_batch_descriptor const&
  {
    return descriptor_;
  }
  [[nodiscard]] auto size() const noexcept -> std::size_t { return descriptor_.size(); }
  [[nodiscard]] auto offset() const noexcept -> std::size_t { return descriptor_.offset(); }
  [[nodiscard]] auto partition() const noexcept -> std::size_t { return descriptor_.partition(); }

 private:
  template <typename, typename, bool>
  friend class kmeans_batch_loader;

  kmeans_batch(DataT const* data,
               kmeans_batch_descriptor const& descriptor,
               std::size_t position,
               int slot)
    : data_(data), descriptor_(descriptor), position_(position), slot_(slot)
  {
  }

  DataT const* data_;
  kmeans_batch_descriptor const& descriptor_;
  std::size_t position_;
  int slot_;
};

/**
 * Read-only batch loader used only by KMeans.
 *
 * The device specialization is a zero-copy view. The host specialization below owns the cyclic
 * H2D pipeline used by out-of-core KMeans: two buffers when prefetching is enabled, or one buffer
 * for serialized execution. Pageable host partitions use batch-sized pinned staging buffers;
 * the input itself is never registered or copied in full.
 */
template <typename DataT, typename IndexT, bool DataOnDevice>
class kmeans_batch_loader;

template <typename DataT, typename IndexT>
class kmeans_batch_loader<DataT, IndexT, true> {
 public:
  kmeans_batch_loader(raft::resources const& res,
                      raft::device_matrix_view<const DataT, IndexT> input,
                      IndexT batch_size,
                      cuda::stream_ref copy_stream,
                      cuda::mr::device_resource_ref mr,
                      bool enable_prefetch)
    : kmeans_batch_loader(res,
                          std::vector<raft::device_matrix_view<const DataT, IndexT>>{input},
                          batch_size,
                          copy_stream,
                          mr,
                          enable_prefetch)
  {
  }

  kmeans_batch_loader(raft::resources const&,
                      std::vector<raft::device_matrix_view<const DataT, IndexT>> const& partitions,
                      IndexT batch_size,
                      cuda::stream_ref,
                      cuda::mr::device_resource_ref,
                      bool)
    : batch_size_(std::max<std::size_t>(static_cast<std::size_t>(batch_size), 1))
  {
    for (std::size_t partition = 0; partition < partitions.size(); ++partition) {
      append_batches(partitions[partition], partition);
    }
  }

  [[nodiscard]] auto num_batches() const noexcept -> std::size_t { return batches_.size(); }
  void start() noexcept {}
  void prefetch(std::size_t) noexcept {}
  void recycle(kmeans_batch<DataT> const&, std::size_t) noexcept {}
  void release(kmeans_batch<DataT> const&) noexcept {}

  [[nodiscard]] auto acquire(std::size_t pos) const -> kmeans_batch<DataT>
  {
    RAFT_EXPECTS(pos < batches_.size(), "KMeans batch position is out of range");
    auto const& batch = batches_[pos];
    return {batch.input.data_handle() + batch.descriptor.offset() * batch.input.extent(1),
            batch.descriptor,
            pos,
            0};
  }

 private:
  void append_batches(raft::device_matrix_view<const DataT, IndexT> input, std::size_t partition)
  {
    if (input.extent(0) == 0) { return; }
    RAFT_EXPECTS(input.data_handle() != nullptr, "non-empty KMeans input partition cannot be null");
    for (std::size_t offset = 0; offset < static_cast<std::size_t>(input.extent(0));
         offset += batch_size_) {
      const auto size = std::min(batch_size_, static_cast<std::size_t>(input.extent(0)) - offset);
      batches_.push_back({input, {size, offset, partition}});
    }
  }

  std::size_t batch_size_ = 0;
  std::vector<kmeans_batch_source<raft::device_matrix_view<const DataT, IndexT>>> batches_;
};

template <typename DataT, typename IndexT>
class kmeans_batch_loader<DataT, IndexT, false> {
 public:
  kmeans_batch_loader(raft::resources const& res,
                      raft::host_matrix_view<const DataT, IndexT> input,
                      IndexT batch_size,
                      cuda::stream_ref copy_stream,
                      cuda::mr::device_resource_ref mr,
                      bool enable_prefetch)
    : kmeans_batch_loader(res,
                          std::vector<raft::host_matrix_view<const DataT, IndexT>>{input},
                          batch_size,
                          copy_stream,
                          mr,
                          enable_prefetch)
  {
  }

  kmeans_batch_loader(raft::resources const& res,
                      std::vector<raft::host_matrix_view<const DataT, IndexT>> const& partitions,
                      IndexT batch_size,
                      cuda::stream_ref copy_stream,
                      cuda::mr::device_resource_ref mr,
                      bool enable_prefetch)
    : res_(&res),
      batch_size_(std::max<std::size_t>(static_cast<std::size_t>(batch_size), 1)),
      copy_stream_(copy_stream),
      enable_prefetch_(enable_prefetch),
      buffer_0_(0, copy_stream, mr),
      buffer_1_(0, copy_stream, mr)
  {
    for (std::size_t partition = 0; partition < partitions.size(); ++partition) {
      append_batches(partitions[partition], partition);
      pageable_partitions_.push_back(partitions[partition].extent(0) > 0 &&
                                     is_pageable(partitions[partition].data_handle()));
    }
    if (batches_.empty()) { return; }

    std::size_t max_batch_elements = 0;
    for (auto const& batch : batches_) {
      max_batch_elements =
        std::max(max_batch_elements,
                 batch.descriptor.size() * static_cast<std::size_t>(batch.input.extent(1)));
    }
    buffer_0_.resize(max_batch_elements, copy_stream_);
    buffer_ptrs_[0] = buffer_0_.data();
    if (num_slots() > 1) {
      buffer_1_.resize(max_batch_elements, copy_stream_);
      buffer_ptrs_[1] = buffer_1_.data();
    }

    if (std::any_of(
          pageable_partitions_.begin(), pageable_partitions_.end(), [](bool v) { return v; })) {
      // Pageable (e.g. mmap-backed) input goes through a three-stage pipeline: a background reader
      // copies batches ahead, in consumption order, into a ring of pinned buffers with several
      // threads (stage 1, disk -> pinned); queue_h2d issues the pinned -> device copy on the copy
      // stream (stage 2) while the main stream computes on the other device slot (stage 3).
      // Already pinned/registered inputs keep the direct H2D path without staging memory.
      stages_.resize(kPinnedStages);
      // Slack so O_DIRECT reads can start at an aligned address and cover an aligned file range.
      const std::size_t slack = (3 * kDirectAlign + sizeof(DataT) - 1) / sizeof(DataT);
      for (auto& st : stages_) {
        st.buf.emplace(
          raft::make_pinned_vector<DataT, std::size_t>(res, max_batch_elements + slack));
        st.h2d_done = make_event();
      }
      // A pageable partition mapped from a file larger than physical memory is read with O_DIRECT:
      // the page cache cannot hold it, so every pass reads it from disk anyway, and going through
      // the cache only adds page reclaim, which limits mmap reads to a few GB/s.
      direct_.resize(partitions.size());
      for (std::size_t p = 0; p < partitions.size(); ++p) {
        if (pageable_partitions_[p]) { direct_[p] = resolve_direct(partitions[p].data_handle()); }
      }
      RAFT_CUDA_TRY(cudaGetDevice(&device_id_));
      reader_ = std::thread([this] { reader_loop(); });
    }
  }

  kmeans_batch_loader(kmeans_batch_loader const&)                    = delete;
  auto operator=(kmeans_batch_loader const&) -> kmeans_batch_loader& = delete;
  kmeans_batch_loader(kmeans_batch_loader&&)                         = delete;
  auto operator=(kmeans_batch_loader&&) -> kmeans_batch_loader&      = delete;

  ~kmeans_batch_loader() noexcept
  {
    if (reader_.joinable()) {
      {
        std::lock_guard lock(mu_);
        stop_ = true;
      }
      cv_.notify_all();
      reader_.join();
    }
    for (auto const& d : direct_) {
      if (d.fd >= 0) { close(d.fd); }
    }
    // Drain both streams before events and staging buffers are destroyed, including on exceptions.
    if (!batches_.empty()) {
      raft::resource::sync_stream(*res_);
      raft::resource::sync_stream(*res_, copy_stream_);
    }
    for (auto event : events_) {
      if (event != nullptr) { RAFT_CUDA_TRY_NO_THROW(cudaEventDestroy(event)); }
    }
  }

  [[nodiscard]] auto num_batches() const noexcept -> std::size_t { return batches_.size(); }

  /** Start the pipeline by staging its first batch. */
  void start()
  {
    if (started_) { return; }
    if (!batches_.empty()) { prefetch(0); }
    started_ = true;
  }

  /** Stage a batch into an available slot; do nothing when both slots are occupied. */
  void prefetch(std::size_t pos)
  {
    RAFT_EXPECTS(pos < batches_.size(), "KMeans batch position is out of range");

    for (int slot = 0; slot < num_slots(); ++slot) {
      if (states_[slot] == slot_state::empty || states_[slot] == slot_state::reusable) {
        stage(slot, pos);
        return;
      }
    }
  }

  /** Make a prefetched batch visible to kernels on the main stream. */
  [[nodiscard]] auto acquire(std::size_t pos) -> kmeans_batch<DataT>
  {
    RAFT_EXPECTS(pos < batches_.size(), "KMeans batch position is out of range");
    for (int slot = 0; slot < num_slots(); ++slot) {
      if (states_[slot] == slot_state::staged && positions_[slot] == pos) {
        RAFT_CUDA_TRY(
          cudaStreamWaitEvent(raft::resource::get_cuda_stream(*res_).get(), ready_[slot], 0));
        states_[slot] = slot_state::acquired;

        auto const& batch = batches_[pos];
        return {buffer_ptrs_[slot], batch.descriptor, pos, slot};
      }
    }
    RAFT_FAIL("KMeans attempted to acquire a batch that was not prefetched");
  }

  /** Record completion of a batch, then refill the same slot with a future batch. */
  void recycle(kmeans_batch<DataT> const& batch, std::size_t next_pos)
  {
    RAFT_EXPECTS(next_pos < batches_.size(), "KMeans batch position is out of range");
    const int slot = validate_acquired(batch);

    // No transfer is needed when the requested future batch is already resident.
    if (positions_[slot] == next_pos) {
      states_[slot] = slot_state::staged;
      return;
    }

    mark_reusable(slot);
    stage(slot, next_pos);
  }

  /** Record completion without scheduling another transfer into the slot. */
  void release(kmeans_batch<DataT> const& batch)
  {
    const int slot = validate_acquired(batch);
    mark_reusable(slot);
  }

 private:
  enum class slot_state { empty, staged, acquired, reusable };

  [[nodiscard]] auto num_slots() const noexcept -> int
  {
    return enable_prefetch_ && batches_.size() > 1 ? 2 : 1;
  }

  void append_batches(raft::host_matrix_view<const DataT, IndexT> input, std::size_t partition)
  {
    if (input.extent(0) == 0) { return; }
    RAFT_EXPECTS(input.data_handle() != nullptr, "non-empty KMeans input partition cannot be null");
    for (std::size_t offset = 0; offset < static_cast<std::size_t>(input.extent(0));
         offset += batch_size_) {
      const auto size = std::min(batch_size_, static_cast<std::size_t>(input.extent(0)) - offset);
      batches_.push_back({input, {size, offset, partition}});
    }
  }

  [[nodiscard]] auto make_event() -> cudaEvent_t
  {
    cudaEvent_t event = nullptr;
    RAFT_CUDA_TRY(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    try {
      events_.push_back(event);
    } catch (...) {
      RAFT_CUDA_TRY_NO_THROW(cudaEventDestroy(event));
      throw;
    }
    return event;
  }

  void stage(int slot, std::size_t pos)
  {
    RAFT_EXPECTS(states_[slot] == slot_state::empty || states_[slot] == slot_state::reusable,
                 "KMeans attempted to overwrite an active batch buffer");
    if (states_[slot] == slot_state::reusable) {
      RAFT_CUDA_TRY(cudaStreamWaitEvent(copy_stream_.get(), reusable_[slot], 0));
    }
    queue_h2d(slot, pos);
    positions_[slot] = pos;
    if (ready_[slot] == nullptr) { ready_[slot] = make_event(); }
    // cudaStreamWaitEvent captures the latest record at the time the wait is submitted, so this
    // per-slot event can be reused after acquire() has enqueued that wait.
    RAFT_CUDA_TRY(cudaEventRecord(ready_[slot], copy_stream_.get()));
    states_[slot] = slot_state::staged;
  }

  void mark_reusable(int slot)
  {
    if (reusable_[slot] == nullptr) { reusable_[slot] = make_event(); }
    // The copy stream consumes this generation's record before the event is recorded again.
    RAFT_CUDA_TRY(cudaEventRecord(reusable_[slot], raft::resource::get_cuda_stream(*res_).get()));
    states_[slot] = slot_state::reusable;
  }

  [[nodiscard]] auto validate_acquired(kmeans_batch<DataT> const& batch) const -> int
  {
    const int slot = batch.slot_;
    RAFT_EXPECTS(slot >= 0 && slot < num_slots() && states_[slot] == slot_state::acquired &&
                   positions_[slot] == batch.position_ && buffer_ptrs_[slot] == batch.data(),
                 "KMeans attempted to release a batch that is not active");
    return slot;
  }

  void queue_h2d(int slot, std::size_t pos)
  {
    auto const& batch = batches_[pos];
    auto const* source =
      batch.input.data_handle() + batch.descriptor.offset() * batch.input.extent(1);
    const auto elements = batch.descriptor.size() * batch.input.extent(1);
    const bool pageable = pageable_partitions_[batch.descriptor.partition()];
    if (!pageable) {
      // Pinned H2D submission returns without waiting for the device-slot reuse event.
      raft::copy(buffer_ptrs_[slot], source, elements, copy_stream_);
      return;
    }
    // Wait for the reader to have batch `pos` in a pinned stage, then queue its H2D. The stage
    // returns to the reader once this copy has completed (h2d_done).
    std::unique_lock lock(mu_);
    if (pos != expected_pos_) {
      // Out-of-order request: restart the read-ahead from `pos`; stale reads are discarded.
      ++generation_;
      next_read_pos_ = pos;
      for (auto& st : stages_) {
        if (st.state == stage_state::ready) { st.state = stage_state::free; }
      }
      cv_.notify_all();
    }
    expected_pos_ = (pos + 1) % batches_.size();
    host_stage* found = nullptr;
    cv_.wait(lock, [&] {
      if (reader_error_) { return true; }
      for (auto& st : stages_) {
        if (st.state == stage_state::ready && st.pos == pos) {
          found = &st;
          return true;
        }
      }
      return false;
    });
    if (reader_error_) { std::rethrow_exception(reader_error_); }
    raft::copy(buffer_ptrs_[slot], found->data, elements, copy_stream_);
    RAFT_CUDA_TRY(cudaEventRecord(found->h2d_done, copy_stream_.get()));
    found->state = stage_state::in_h2d;
    found->order = h2d_counter_++;
    lock.unlock();
    cv_.notify_all();
  }

  struct direct_source {
    int fd                  = -1;
    std::size_t file_offset = 0;  // file offset of the partition's first element
  };
  static constexpr std::size_t kDirectAlign = 4096;
  /** Pinned read-ahead buffers of a batch each, and threads that fill one buffer. */
  static constexpr int kPinnedStages = 4;
  static constexpr int kReadThreads  = 8;

  /**
   * If `ptr` lies in a mapping of a regular file larger than physical memory (found in
   * /proc/self/maps), opens that file with O_DIRECT and returns it with the file offset of `ptr`.
   */
  static direct_source resolve_direct(DataT const* ptr)
  {
    const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
      std::istringstream ls(line);
      std::string range, perms, offset, dev, inode, path;
      ls >> range >> perms >> offset >> dev >> inode;
      std::getline(ls >> std::ws, path);
      const auto dash         = range.find('-');
      const std::uintptr_t lo = std::stoull(range.substr(0, dash), nullptr, 16);
      const std::uintptr_t hi = std::stoull(range.substr(dash + 1), nullptr, 16);
      if (addr < lo || addr >= hi) { continue; }
      if (path.empty() || path[0] != '/') { return {}; }
      const int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
      if (fd < 0) { return {}; }
      struct stat st {};
      const auto phys_bytes = static_cast<std::uintmax_t>(sysconf(_SC_PHYS_PAGES)) *
                              static_cast<std::uintmax_t>(sysconf(_SC_PAGESIZE));
      if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
          static_cast<std::uintmax_t>(st.st_size) <= phys_bytes) {
        close(fd);
        return {};
      }
      return {fd, static_cast<std::size_t>(std::stoull(offset, nullptr, 16)) + (addr - lo)};
    }
    return {};
  }

  /**
   * O_DIRECT parallel read of `bytes` at file offset `off`; returns the data pointer in `buf`, or
   * nullptr if a read failed.
   */
  DataT* read_direct(int fd, std::size_t off, std::size_t bytes, DataT* buf)
  {
    const auto A        = kDirectAlign;
    auto* base          = reinterpret_cast<char*>(
      (reinterpret_cast<std::uintptr_t>(buf) + A - 1) & ~static_cast<std::uintptr_t>(A - 1));
    const auto begin    = off & ~(A - 1);
    const auto shift    = off - begin;
    const auto total    = ((shift + bytes + A - 1) / A) * A;
    const int n         = kReadThreads;
    const auto chunk    = (((total + n - 1) / n) + A - 1) / A * A;
    std::vector<std::thread> workers;
    std::vector<int> errs(n, 0);
    for (int t = 0; t < n; ++t) {
      const std::size_t b = std::min(total, static_cast<std::size_t>(t) * chunk);
      const std::size_t e = std::min(total, b + chunk);
      if (b >= e) { break; }
      workers.emplace_back([=, &errs] {
        std::size_t done = b;
        while (done < e) {
          const auto r = pread(fd, base + done, e - done, static_cast<off_t>(begin + done));
          if (r < 0) {
            if (errno == EINTR) { continue; }
            errs[t] = errno;
            return;
          }
          if (r == 0) { break; }  // end of file: the tail past the data is padding
          done += static_cast<std::size_t>(r);
        }
        if (done < std::min(e, shift + bytes)) { errs[t] = EIO; }
      });
    }
    for (auto& w : workers) {
      w.join();
    }
    for (int e : errs) {
      if (e != 0) { return nullptr; }
    }
    return reinterpret_cast<DataT*>(base + shift);
  }

  /** Copy one batch from (pageable) input into a pinned stage with `kReadThreads` threads. */
  DataT* read_batch(std::size_t pos, DataT* dst)
  {
    auto const& batch = batches_[pos];
    auto const* src = batch.input.data_handle() + batch.descriptor.offset() * batch.input.extent(1);
    const std::size_t bytes = batch.descriptor.size() * batch.input.extent(1) * sizeof(DataT);
    auto& direct            = direct_[batch.descriptor.partition()];
    if (direct.fd >= 0) {
      const auto off =
        direct.file_offset + batch.descriptor.offset() * batch.input.extent(1) * sizeof(DataT);
      if (auto* data = read_direct(direct.fd, off, bytes, dst); data != nullptr) { return data; }
      // O_DIRECT is not usable here (e.g. unsupported by the file system): copy from the mapping.
      RAFT_LOG_DEBUG("KMeans batch loader: O_DIRECT read failed, copying from the mapping");
      close(direct.fd);
      direct.fd = -1;
    }
    // Ask the kernel to start reading the batch after this one while this one is copied.
    const auto next = (pos + 1) % batches_.size();
    if (pageable_partitions_[batches_[next].descriptor.partition()]) {
      auto const& nb = batches_[next];
      auto const* nsrc =
        reinterpret_cast<const char*>(nb.input.data_handle() + nb.descriptor.offset() * nb.input.extent(1));
      const std::size_t nbytes = nb.descriptor.size() * nb.input.extent(1) * sizeof(DataT);
      const auto page          = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
      const auto begin         = reinterpret_cast<std::uintptr_t>(nsrc) & ~(page - 1);
      const auto end           = reinterpret_cast<std::uintptr_t>(nsrc) + nbytes;
      static_cast<void>(posix_madvise(reinterpret_cast<void*>(begin), end - begin, POSIX_MADV_WILLNEED));
    }
    const int n                = kReadThreads;
    const std::size_t chunk    = (bytes + n - 1) / n;
    std::vector<std::thread> workers;
    workers.reserve(n);
    for (int t = 0; t < n; ++t) {
      const std::size_t b = std::min(bytes, static_cast<std::size_t>(t) * chunk);
      const std::size_t e = std::min(bytes, b + chunk);
      if (b >= e) { break; }
      workers.emplace_back([=] {
        std::memcpy(reinterpret_cast<char*>(dst) + b, reinterpret_cast<const char*>(src) + b, e - b);
      });
    }
    for (auto& w : workers) {
      w.join();
    }
    return dst;
  }

  /** Stage 1: read batches ahead, in the cyclic order KMeans consumes them, into free stages. */
  void reader_loop()
  {
    try {
      RAFT_CUDA_TRY(cudaSetDevice(device_id_));
      std::unique_lock lock(mu_);
      while (!stop_) {
        host_stage* st = nullptr;
        for (auto& s : stages_) {
          if (s.state == stage_state::free) {
            st = &s;
            break;
          }
        }
        if (st == nullptr) {
          // Reclaim the oldest stage whose H2D was queued once that copy has finished.
          host_stage* oldest = nullptr;
          for (auto& s : stages_) {
            if (s.state == stage_state::in_h2d && (oldest == nullptr || s.order < oldest->order)) {
              oldest = &s;
            }
          }
          if (oldest == nullptr) {
            cv_.wait(lock);
            continue;
          }
          auto event = oldest->h2d_done;
          lock.unlock();
          RAFT_CUDA_TRY(cudaEventSynchronize(event));
          lock.lock();
          if (oldest->state == stage_state::in_h2d) { oldest->state = stage_state::free; }
          continue;
        }
        const std::size_t pos = next_read_pos_;
        next_read_pos_        = (pos + 1) % batches_.size();
        const auto gen        = generation_;
        st->state             = stage_state::reading;
        st->pos               = pos;
        if (!pageable_partitions_[batches_[pos].descriptor.partition()]) {
          st->state = stage_state::free;  // pinned partitions are copied directly
          continue;
        }
        lock.unlock();
        DataT* data = read_batch(pos, st->buf->data_handle());
        lock.lock();
        st->data  = data;
        st->state = gen == generation_ ? stage_state::ready : stage_state::free;
        cv_.notify_all();
      }
    } catch (...) {
      std::lock_guard guard(mu_);
      reader_error_ = std::current_exception();
      cv_.notify_all();
    }
  }

  static bool is_pageable(DataT const* ptr)
  {
    cudaPointerAttributes attributes{};
    auto status = cudaPointerGetAttributes(&attributes, ptr);
    if (status == cudaErrorInvalidValue) {
      // Older CUDA runtimes report unregistered host pointers as invalid rather than returning
      // cudaMemoryTypeUnregistered. Clear only this expected error before subsequent CUDA calls.
      static_cast<void>(cudaGetLastError());
      return true;
    }
    RAFT_CUDA_TRY(status);
    return attributes.type == cudaMemoryTypeUnregistered;
  }

  raft::resources const* res_ = nullptr;
  std::size_t batch_size_     = 0;
  std::vector<kmeans_batch_source<raft::host_matrix_view<const DataT, IndexT>>> batches_;
  cuda::stream_ref copy_stream_;
  bool enable_prefetch_ = false;
  rmm::device_uvector<DataT> buffer_0_;
  rmm::device_uvector<DataT> buffer_1_;
  DataT* buffer_ptrs_[2] = {nullptr, nullptr};
  std::optional<std::size_t> positions_[2];
  bool started_            = false;
  slot_state states_[2]    = {slot_state::empty, slot_state::empty};
  cudaEvent_t ready_[2]    = {nullptr, nullptr};
  cudaEvent_t reusable_[2] = {nullptr, nullptr};
  std::vector<cudaEvent_t> events_;
  std::vector<bool> pageable_partitions_;

  // Stage-1 (disk -> pinned) read-ahead for pageable partitions; see the constructor.
  enum class stage_state { free, reading, ready, in_h2d };
  struct host_stage {
    std::optional<raft::pinned_vector<DataT, std::size_t>> buf;
    DataT* data             = nullptr;  // batch start inside buf
    std::size_t pos         = 0;
    stage_state state       = stage_state::free;
    cudaEvent_t h2d_done    = nullptr;
    unsigned long long order = 0;
  };
  std::vector<host_stage> stages_;
  std::vector<direct_source> direct_;
  int device_id_    = 0;
  std::mutex mu_;
  std::condition_variable cv_;
  std::thread reader_;
  std::size_t next_read_pos_          = 0;
  std::size_t expected_pos_           = 0;
  unsigned long long generation_      = 0;
  unsigned long long h2d_counter_     = 0;
  bool stop_                          = false;
  std::exception_ptr reader_error_;
};

}  // namespace cuvs::cluster::kmeans::detail
