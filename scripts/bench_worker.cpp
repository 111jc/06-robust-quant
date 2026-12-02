#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

struct Model;
extern "C" void init(const char *);
extern "C" Model * open_model(const char *, int, int, int, int, int);
extern "C" void close_model(Model *);
extern "C" int forward(Model *, const int *, int, int, int);

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point from) {
    return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
}
static PROCESS_MEMORY_COUNTERS memory() {
    PROCESS_MEMORY_COUNTERS c{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof(c))) std::exit(5);
    return c;
}
struct CpuTime { std::uint64_t total, idle; };
static std::uint64_t ticks(FILETIME f) {
    return (std::uint64_t(f.dwHighDateTime) << 32) | f.dwLowDateTime;
}
static CpuTime cpu_time() {
    FILETIME idle, kernel, user;
    if (!GetSystemTimes(&idle,&kernel,&user)) std::exit(6);
    return {ticks(kernel) + ticks(user), ticks(idle)};
}

int main(int argc, char ** argv) {
    if (argc != 4) return 1;
    const auto mask = static_cast<DWORD_PTR>(std::stoull(argv[3]));
    if (!SetProcessAffinityMask(GetCurrentProcess(), mask)) return 2;
    int threads, ctx, batch, n_dec;
    std::ifstream input(argv[2]);
    if (!(input >> threads >> ctx >> batch >> n_dec)) return 3;
    std::vector<int> prefix(batch), next(n_dec);
    for (auto & t : prefix) if (!(input >> t)) return 3;
    for (auto & t : next) if (!(input >> t)) return 3;
    init("cache/bin");
    MEMORYSTATUSEX system_mem{}; system_mem.dwLength=sizeof(system_mem);
    if (!GlobalMemoryStatusEx(&system_mem)) return 5;
    const auto before = memory();
    const auto cpu_start = cpu_time();
    auto begin = Clock::now();
    Model * m = open_model(argv[1],threads,ctx,batch,-1,0);
    if (!m) return 4;
    const double load_ms = ms(begin);
    const auto loaded = memory(); // before the first token or warmup
    double prefill=0., step=0.;
    for (int rep=0; rep<2; ++rep) {
        begin = Clock::now();
        if (forward(m,prefix.data(),batch,0,0)) return 7;
        prefill = ms(begin);
        begin = Clock::now();
        for (int i=0; i<n_dec; ++i) if (forward(m,&next[i],1,batch+i,0)) return 8;
        step = ms(begin)/n_dec;
    }
    const auto cpu_end=cpu_time();
    const auto total=cpu_end.total-cpu_start.total;
    const double busy=total ? 100.*(1.-double(cpu_end.idle-cpu_start.idle)/total) : 0.;
    close_model(m);
    std::cout << std::setprecision(12)
      << "{\"available_memory_pre_bytes\":" << system_mem.ullAvailPhys
      << ",\"system_cpu_pct_window\":" << busy
      << ",\"base_rss_bytes\":" << before.WorkingSetSize
      << ",\"preload_peak_bytes\":" << before.PeakWorkingSetSize
      << ",\"load_peak_bytes\":" << loaded.PeakWorkingSetSize
      << ",\"loaded_rss_bytes\":" << loaded.WorkingSetSize
      << ",\"load_ms\":" << load_ms
      << ",\"prefill_ms\":" << prefill
      << ",\"decode_ms_per_token\":" << step
      << ",\"threads\":" << threads << ",\"ctx\":" << ctx
      << ",\"batch\":" << batch << ",\"decode_n\":" << n_dec << "}\n";
}
