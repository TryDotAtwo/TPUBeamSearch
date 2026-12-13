#pragma once

// Compile the two unused collective wrappers in the donor's threshold.cu on
// single-GPU Windows. Any call aborts the process before it can emit a
// successful fixture. The oracle uses only local CUDA entry points.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdlib>

using ncclComm_t = struct ncclComm*;
enum ncclResult_t { ncclSuccess = 0 };
enum ncclDataType_t { ncclUint32 = 3, ncclUint64 = 5 };
enum ncclRedOp_t { ncclSum = 0 };

inline const char* ncclGetErrorString(ncclResult_t) { std::abort(); }
inline ncclResult_t ncclAllReduce(const void*, void*, std::size_t, ncclDataType_t,
                                 ncclRedOp_t, ncclComm_t, cudaStream_t) { std::abort(); }
inline ncclResult_t ncclAllGather(const void*, void*, std::size_t, ncclDataType_t,
                                 ncclComm_t, cudaStream_t) { std::abort(); }
