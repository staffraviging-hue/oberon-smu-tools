#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <unistd.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>

typedef struct {
    int core_id;
    double duration_s;
    uint64_t iters;
} worker_arg_t;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void* bench_worker(void* p) {
    worker_arg_t* arg = (worker_arg_t*)p;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(arg->core_id, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

    struct sched_param sp = { .sched_priority = 50 };
    pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);

    double stop = now_sec() + arg->duration_s;
    uint64_t count = 0;
    double x = 1.0001 + arg->core_id * 0.0001;
    while (now_sec() < stop) {
        for (int i = 0; i < 10000; i++) {
            x = (x * 1.000001) + 0.000001;
        }
        count++;
    }
    if (x == 0.0) printf("guard");
    arg->iters = count;
    return NULL;
}

static uint64_t read_msr(int cpu, uint32_t reg) {
    char path[64];
    snprintf(path, sizeof(path), "/dev/cpu/%d/msr", cpu);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    uint64_t val = 0;
    if (pread(fd, &val, sizeof(val), reg) != sizeof(val)) val = 0;
    close(fd);
    return val;
}

int main(int argc, char** argv) {
    double dur = (argc > 1) ? atof(argv[1]) : 30.0;
    int phys_cores[8] = {0, 2, 4, 6, 8, 10, 12, 14};
    pthread_t threads[8];
    worker_arg_t args[8];

    uint64_t m0 = read_msr(0, 0xE7);
    uint64_t a0 = read_msr(0, 0xE8);

    for (int i = 0; i < 8; i++) {
        args[i].core_id = phys_cores[i];
        args[i].duration_s = dur;
        args[i].iters = 0;
        pthread_create(&threads[i], NULL, bench_worker, &args[i]);
    }

    uint64_t total_iters = 0;
    for (int i = 0; i < 8; i++) {
        pthread_join(threads[i], NULL);
        total_iters += args[i].iters;
    }

    uint64_t m1 = read_msr(0, 0xE7);
    uint64_t a1 = read_msr(0, 0xE8);
    double eff_mhz = (m1 > m0) ? 3600.0 * ((double)(a1 - a0) / (double)(m1 - m0)) : 0.0;

    printf("Duration=%.1fs | EffClock=%.2f MHz | PinnedWorkDone=%lu\n", dur, eff_mhz, total_iters);
    return 0;
}
