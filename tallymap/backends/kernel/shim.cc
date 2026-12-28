// tallymap kernel backend, CUDA target: ONE generic XLA FFI handler that launches NVRTC-compiled simt kernels.
//
// Python compiles a kernel module (CUBIN) per program and registers its image here under a 64-bit id
// (tallymap_register).  At execution the handler lazily loads the module into the CURRENT CUDA context
// (the one XLA runs the stream in), memsets the first n_zero result buffers, and launches
//   sj_prep  (optional, flags & 1)  spawn queue: sequence numbers init
//   sj_main                         persistent threads, occupancy-sized grid
//   sj_post  (optional, flags & 2)  scratch accumulator -> output conversion
// on XLA's stream.  Every kernel takes (by-value struct of all buffer pointers: args first, then results; i64 n_items).
// n_items is a RUNTIME argument (one cubin for every N).  flags & 4: grid not capped by n_items (spawn).
// flags & 8: schedule='pool' (kernel.py POOL): sj_main is one round over a pool of live items, and pool_rounds below
// launches rounds until every item has ended, with sj_count / sj_order and one host read between two of them.
//
// Only the CUDA driver API is used, resolved with dlopen("libcuda.so.1"), so this file needs no CUDA
// headers and builds with a plain host C++17 compiler against jax.ffi.include_dir().
#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

typedef struct CUstream_st* cudaStream_t;
typedef int CUresult;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUcontext;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;

// The host struct is the LARGEST kernel's (kernel.py SJ_MAXP, the driver's 32,764-byte parameter limit):
// cuLaunchKernel copies the parameter size the kernel's image declares (the program's own buffer count), so a
// kernel reads its prefix.
#define SJ_MAXP 4094
struct SjParams { void* p[SJ_MAXP]; };

namespace {

struct Drv {
  bool ok = false;
  std::string err;
  CUresult (*CtxGetCurrent)(CUcontext*) = nullptr;
  CUresult (*CtxGetDevice)(CUdevice*) = nullptr;
  CUresult (*ModuleLoadData)(CUmodule*, const void*) = nullptr;
  CUresult (*ModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
  CUresult (*LaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                           cudaStream_t, void**, void**) = nullptr;
  CUresult (*MemsetD8Async)(CUdeviceptr, unsigned char, size_t, cudaStream_t) = nullptr;
  CUresult (*Occupancy)(int*, CUfunction, int, size_t) = nullptr;
  CUresult (*DeviceGetAttribute)(int*, int, CUdevice) = nullptr;
  CUresult (*GetErrorString)(CUresult, const char**) = nullptr;
  CUresult (*StreamSynchronize)(cudaStream_t) = nullptr;
  CUresult (*MemcpyDtoH)(void*, CUdeviceptr, size_t) = nullptr;
  CUresult (*MemcpyHtoD)(CUdeviceptr, const void*, size_t) = nullptr;
  CUresult (*FuncGetAttribute)(int*, int, CUfunction) = nullptr;   // optional: only for the out-of-memory message
};

template <class F>
bool sym(void* h, const char* name, F& f) {
  f = reinterpret_cast<F>(dlsym(h, name));
  return f != nullptr;
}

Drv& drv() {
  static Drv d;
  static std::once_flag once;
  std::call_once(once, [] {
    void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!h) { d.err = "dlopen libcuda.so.1 failed"; return; }
    bool ok = sym(h, "cuCtxGetCurrent", d.CtxGetCurrent) && sym(h, "cuCtxGetDevice", d.CtxGetDevice) &&
              sym(h, "cuModuleLoadData", d.ModuleLoadData) && sym(h, "cuModuleGetFunction", d.ModuleGetFunction) &&
              sym(h, "cuLaunchKernel", d.LaunchKernel) && sym(h, "cuMemsetD8Async", d.MemsetD8Async) &&
              sym(h, "cuOccupancyMaxActiveBlocksPerMultiprocessor", d.Occupancy) &&
              sym(h, "cuDeviceGetAttribute", d.DeviceGetAttribute) && sym(h, "cuGetErrorString", d.GetErrorString) &&
              sym(h, "cuStreamSynchronize", d.StreamSynchronize) && sym(h, "cuMemcpyDtoH_v2", d.MemcpyDtoH) &&
              sym(h, "cuMemcpyHtoD_v2", d.MemcpyHtoD);
    if (!ok) { d.err = "missing CUDA driver symbol"; return; }
    sym(h, "cuFuncGetAttribute", d.FuncGetAttribute);
    d.ok = true;
  });
  return d;
}

std::string cuerr(CUresult r) {
  const char* s = nullptr;
  if (drv().GetErrorString) drv().GetErrorString(r, &s);
  return std::string("CUDA driver error ") + std::to_string(r) + ": " + (s ? s : "?");
}

struct Loaded {
  CUmodule mod = nullptr;
  CUfunction main = nullptr, prep = nullptr, post = nullptr, count = nullptr, order = nullptr;
  int sms = 0, occ = 0;
  int regs = -1, local = -1, shared = -1, per_sm = 0, block = 0;   // sj_main's resources (tallymap_kernel_info)
};

// A launch that fails with CUDA_ERROR_OUT_OF_MEMORY is, in practice, the per-thread LOCAL memory (large per-item
// arrays, register spills) that the driver reserves for every resident thread, outside XLA's memory pool.  JAX
// preallocates 75% of the GPU by default, so a kernel can fail there that runs with the pool turned off.
// MEASURED on L40S: the forced-dense reverse kernel of tests/reverse.py (82 KB/thread, ~17 GiB at full residency)
// fails under the default preallocation and passes with XLA_PYTHON_CLIENT_PREALLOCATE=false or MEM_FRACTION=.5.
std::string launch_err(const char* what, CUresult r, CUfunction f, int sms, const std::string& note) {
  std::string s = std::string(what) + ": " + cuerr(r);
  if (r != 2 /*CUDA_ERROR_OUT_OF_MEMORY*/) return s;
  int local = -1, per_sm = 0;
  CUdevice dev;
  if (drv().FuncGetAttribute) drv().FuncGetAttribute(&local, 3 /*CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES*/, f);
  if (!drv().CtxGetDevice(&dev)) drv().DeviceGetAttribute(&per_sm, 39 /*MAX_THREADS_PER_MULTIPROCESSOR*/, dev);
  s += ". Launching the kernel needs device memory outside JAX's memory pool";
  if (local > 0 && per_sm > 0) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), ": %d bytes of local memory per thread, which the CUDA driver reserves for "
                  "every resident thread (%.1f GiB on this GPU)", local, (double)local * per_sm * sms / (1 << 30));
    s += buf;
  }
  if (!note.empty()) s += ". " + note.substr(0, note.size() - (note.back() == '.' ? 1 : 0));
  s += ". JAX preallocates 75% of GPU memory by default: set XLA_PYTHON_CLIENT_PREALLOCATE=false, or a lower "
       "XLA_PYTHON_CLIENT_MEM_FRACTION, before JAX starts; or make the per-item state smaller (large per-item "
       "arrays live in local memory)";
  return s;
}

struct Entry {
  std::string image;
  std::string note;   // appended to an out-of-memory launch error (the schedule that ran: cuda.schedule_note)
  std::unordered_map<CUcontext, Loaded> loaded;
};

std::mutex g_mu;
std::unordered_map<int64_t, Entry> g_reg;

struct Round { long long started, steps; int32_t slots, live, run, pad; };   // kernel.py POOL: SjRound

// schedule='pool': rounds until every item has ended.  group, count: the pool's buffers (the slots' groups, u32
// counts[groups + 1], the last one the free slots').  "" or the error.  The host waits for the stream once a round.
std::string pool_rounds(const Loaded& L, SjParams& P, long long n_items, int slots, CUdeviceptr count, int groups,
                        int block, cudaStream_t stream, const std::string& note) {
  Drv& d = drv();
  Round R = {0, 1, slots, 0, 0, 0};
  void* kp[] = {&P, &n_items, &R};
  const size_t bytes = sizeof(uint32_t) * (groups + 1);
  std::vector<uint32_t> c(groups + 1);
  // nothing left to start and few items live: each runs to its end in one last round, so an item far longer than the
  // others costs no round per step.  Few: a quarter of the threads the card holds.
  const long long few = (long long)L.sms * L.occ * block / 4;
  const int grid = L.sms * 4;
  CUresult r;
  for (;;) {
    const long long left = n_items - R.started;
    const int fresh = (int)(left < slots - R.live ? left : slots - R.live);
    R.run = R.live + fresh;
    if (R.run == 0) return "";
    if (left == fresh && R.run <= few) R.steps = INT64_MAX;
    r = d.LaunchKernel(L.main, (unsigned)((R.run + block - 1) / block), 1, 1, block, 1, 1, 0, stream, kp, nullptr);
    if (r) return launch_err("sj_main", r, L.main, L.sms, note);
    if (R.steps != 1) return "";
    if ((r = d.MemsetD8Async(count, 0, bytes, stream)) ||
        (r = d.LaunchKernel(L.count, grid, 1, 1, 256, 1, 1, 0, stream, kp, nullptr)) ||
        (r = d.StreamSynchronize(stream)) || (r = d.MemcpyDtoH(c.data(), count, bytes)))
      return "sj_count: " + cuerr(r);
    R.started += fresh;
    uint32_t at = 0;
    for (int j = 0; j <= groups; ++j) {       // counts -> first places; the free slots' is the live items' number
      const uint32_t n = c[j];
      c[j] = at;
      at += n;
    }
    R.live = (int32_t)c[groups];
    if ((r = d.MemcpyHtoD(count, c.data(), bytes)) ||
        (r = d.LaunchKernel(L.order, grid, 1, 1, 256, 1, 1, 0, stream, kp, nullptr)))
      return "sj_order: " + cuerr(r);
  }
}

}  // namespace

extern "C" int tallymap_register(int64_t id, const char* data, size_t n, const char* note) {
  std::lock_guard<std::mutex> lk(g_mu);
  Entry& e = g_reg[id];
  if (e.image.empty()) {
    e.image.assign(data, n);
    e.note = note ? note : "";
  }
  return 0;
}

// sj_main's resources once the kernel has been loaded (by its first launch) in some context: out = registers per
// thread, local memory bytes per thread, static shared bytes per block, resident blocks per SM at the launch block
// size, SMs, max resident threads per SM, block size.  -> 1, or 0 when the kernel has not been loaded yet.
extern "C" int tallymap_kernel_info(int64_t id, long long* out) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_reg.find(id);
  if (it == g_reg.end() || it->second.loaded.empty()) return 0;
  const Loaded& L = it->second.loaded.begin()->second;
  const long long v[7] = {L.regs, L.local, L.shared, L.occ, L.sms, L.per_sm, L.block};
  for (int i = 0; i < 7; ++i) out[i] = v[i];
  return 1;
}

static ffi::Error SjLaunchImpl(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets,
                               int64_t kernel_id, int32_t block, int32_t n_zero, int32_t flags,
                               int64_t n_items) {
  Drv& d = drv();
  if (!d.ok) return ffi::Error(ffi::ErrorCode::kInternal, "tallymap: " + d.err);
  CUcontext ctx = nullptr;
  CUresult r = d.CtxGetCurrent(&ctx);
  if (r) return ffi::Error(ffi::ErrorCode::kInternal, cuerr(r));
  Loaded L;
  std::string note;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_reg.find(kernel_id);
    if (it == g_reg.end())
      return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                        "tallymap: kernel id not registered in this process: " + std::to_string(kernel_id));
    Entry& e = it->second;
    auto lt = e.loaded.find(ctx);
    if (lt == e.loaded.end()) {
      Loaded n;
      r = d.ModuleLoadData(&n.mod, e.image.data());
      if (r) return ffi::Error(ffi::ErrorCode::kInternal, "cuModuleLoadData: " + cuerr(r));
      r = d.ModuleGetFunction(&n.main, n.mod, "sj_main");
      if (r) return ffi::Error(ffi::ErrorCode::kInternal, "sj_main: " + cuerr(r));
      if (flags & 1) { r = d.ModuleGetFunction(&n.prep, n.mod, "sj_prep"); if (r) return ffi::Error(ffi::ErrorCode::kInternal, cuerr(r)); }
      if (flags & 2) { r = d.ModuleGetFunction(&n.post, n.mod, "sj_post"); if (r) return ffi::Error(ffi::ErrorCode::kInternal, cuerr(r)); }
      if ((flags & 8) && ((r = d.ModuleGetFunction(&n.count, n.mod, "sj_count")) ||
                          (r = d.ModuleGetFunction(&n.order, n.mod, "sj_order"))))
        return ffi::Error(ffi::ErrorCode::kInternal, cuerr(r));
      // every query is checked: a failed one left sms / occ at 0 and the launch ran a silent 1-block grid
      CUdevice dev;
      auto q = [](CUresult rr, const char* what) {
        return ffi::Error(ffi::ErrorCode::kInternal, std::string("tallymap: ") + what + ": " + cuerr(rr)); };
      if ((r = d.CtxGetDevice(&dev))) return q(r, "cuCtxGetDevice");
      if ((r = d.DeviceGetAttribute(&n.sms, 16 /*CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT*/, dev)))
        return q(r, "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)");
      if ((r = d.Occupancy(&n.occ, n.main, block, 0))) return q(r, "cuOccupancyMaxActiveBlocksPerMultiprocessor");
      if (n.sms < 1) return ffi::Error(ffi::ErrorCode::kInternal, "tallymap: the device reports no multiprocessors");
      if (n.occ < 1) n.occ = 1;    // (0 with a valid query: the block does not fit at all; the launch then says why)
      if (d.FuncGetAttribute) {
        if ((r = d.FuncGetAttribute(&n.regs, 4 /*CU_FUNC_ATTRIBUTE_NUM_REGS*/, n.main)) ||
            (r = d.FuncGetAttribute(&n.local, 3 /*CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES*/, n.main)) ||
            (r = d.FuncGetAttribute(&n.shared, 1 /*CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES*/, n.main)))
          return q(r, "cuFuncGetAttribute");
      }
      if ((r = d.DeviceGetAttribute(&n.per_sm, 39 /*MAX_THREADS_PER_MULTIPROCESSOR*/, dev)))
        return q(r, "cuDeviceGetAttribute(MAX_THREADS_PER_MULTIPROCESSOR)");
      n.block = block;
      lt = e.loaded.emplace(ctx, n).first;
    }
    L = lt->second;
    note = e.note;
  }
  SjParams P;
  std::memset(&P, 0, sizeof(P));
  size_t np = 0;
  const size_t na = args.size(), nr = rets.size();
  if (na + nr > SJ_MAXP) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "tallymap: too many buffers");
  for (size_t i = 0; i < na; ++i) {
    auto b = args.get<ffi::AnyBuffer>(i);
    if (!b.has_value()) return b.error();
    P.p[np++] = b->untyped_data();
  }
  for (size_t i = 0; i < nr; ++i) {
    auto b = rets.get<ffi::AnyBuffer>(i);
    if (!b.has_value()) return b.error();
    void* ptr = (*b)->untyped_data();
    P.p[np++] = ptr;
    if ((int)i < n_zero && (*b)->size_bytes() > 0) {
      r = d.MemsetD8Async((CUdeviceptr)ptr, 0, (*b)->size_bytes(), stream);
      if (r) return ffi::Error(ffi::ErrorCode::kInternal, "memset: " + cuerr(r));
    }
  }
  if (n_items <= 0) return ffi::Error::Success();
  long long nn = n_items;
  void* kp[] = {&P, &nn};
  const int aux_grid = L.sms * 4;
  if (flags & 1) {
    r = d.LaunchKernel(L.prep, aux_grid, 1, 1, 256, 1, 1, 0, stream, kp, nullptr);
    if (r) return ffi::Error(ffi::ErrorCode::kInternal, launch_err("sj_prep", r, L.prep, L.sms, note));
  }
  if (flags & 8) {                       // (the last results: the slots' state, groups, order, the groups' counts)
    auto b = rets.get<ffi::AnyBuffer>(nr - 3), c = rets.get<ffi::AnyBuffer>(nr - 1);
    if (!b.has_value()) return b.error();
    if (!c.has_value()) return c.error();
    const std::string e = pool_rounds(L, P, nn, (int)((*b)->size_bytes() / 4), (CUdeviceptr)(*c)->untyped_data(),
                                      (int)((*c)->size_bytes() / 4) - 1, block, stream, note);
    if (!e.empty()) return ffi::Error(ffi::ErrorCode::kInternal, e);
  } else {
    long long g = (long long)L.sms * L.occ;
    long long need = (n_items + block - 1) / block;
    if (g > need && !(flags & 4)) g = need;
    if (g < 1) g = 1;
    r = d.LaunchKernel(L.main, (unsigned)g, 1, 1, block, 1, 1, 0, stream, kp, nullptr);
    if (r) return ffi::Error(ffi::ErrorCode::kInternal, launch_err("sj_main", r, L.main, L.sms, note));
  }
  if (flags & 2) {
    r = d.LaunchKernel(L.post, aux_grid, 1, 1, 256, 1, 1, 0, stream, kp, nullptr);
    if (r) return ffi::Error(ffi::ErrorCode::kInternal, launch_err("sj_post", r, L.post, L.sms, note));
  }
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(TallymapLaunch, SjLaunchImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets()
                                  .Attr<int64_t>("kernel_id")
                                  .Attr<int32_t>("block")
                                  .Attr<int32_t>("n_zero")
                                  .Attr<int32_t>("flags")
                                  .Attr<int64_t>("n_items"));
