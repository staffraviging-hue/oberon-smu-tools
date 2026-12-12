/*
 * bench_avx2.c - AMD 4700S (Oberon) full-package AVX2/FMA thermal + clock probe.
 *
 * One worker thread per logical CPU (default 0..N-1), each running:
 *   - a dense L1-resident AVX2 FMA burst (2 x 256-bit FMAs per load)
 *   - a streaming 1 MiB memory-pressure pass (read-modify-write, AVX2 FMA)
 * while the main thread samples:
 *   - Tctl from k10temp (millidegrees C)
 *   - fan2_input RPM from it87
 *   - APERF/MPERF (MSR 0xE8/0xE7) per logical CPU -> effective clock
 *   - counted vector FMA throughput -> GFLOPS
 *
 * Build:
 *   gcc -O3 -march=znver2 -mavx2 -mfma -pthread -static -o bench_avx2 bench_avx2.c
 *
 * Run (root, for /dev/cpu/N/msr):
 *   ./bench_avx2 -d 60 -l "CO=-20" --csv /tmp/co-20.csv \
 *                --tctl /sys/class/hwmon/hwmon0 --fan /sys/class/hwmon/hwmon1
 *
 * Thermal guard: if Tctl exceeds --max-temp (default 97 C) the run aborts
 * early, workers are stopped and the RESULT line carries thermal_abort=1.
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <signal.h>
#include <time.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <sys/resource.h>
#include <sys/types.h>
#include <immintrin.h>

#define MAX_CPUS        256
#define HOT_FLOATS      2048          /* 8 KiB per thread, L1 resident      */
#define SWEEPS          1000          /* dense FMA sweeps per outer loop    */
#define COLD_FLOATS     (256 * 1024)  /* 1 MiB per thread, memory pressure  */
#define FLOPS_PER_FMA   16.0          /* 8 lanes x (mul + add)              */
#define BASE_MHZ        3600.0        /* 4700S P0 / MPERF reference clock   */

typedef struct {
    int              cpu;
    float           *hot;
    float           *cold;
    float           *sink;
    _Atomic unsigned long long vfma;  /* vector FMA ops executed          */
    unsigned long long iters;
} worker_t;

static _Atomic int  g_stop;
static double       g_stop_at;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void on_signal(int sig) {
    (void)sig;
    atomic_store_explicit(&g_stop, 1, memory_order_relaxed);
}

static void *worker_main(void *p) {
    worker_t *w = (worker_t *)p;

    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(w->cpu, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    (void)setpriority(PRIO_PROCESS, 0, -10);

    const __m256 c1 = _mm256_set1_ps(0.9999999f);
    const __m256 d1 = _mm256_set1_ps(1e-7f);
    const __m256 c2 = _mm256_set1_ps(0.9999998f);
    const __m256 d2 = _mm256_set1_ps(2e-7f);

    __m256 a0 = _mm256_set1_ps(1.0f);
    __m256 a1 = _mm256_set1_ps(1.0f);
    __m256 a2 = _mm256_set1_ps(1.0f);
    __m256 a3 = _mm256_set1_ps(1.0f);
    __m256 a4 = _mm256_set1_ps(1.0f);
    __m256 a5 = _mm256_set1_ps(1.0f);
    __m256 a6 = _mm256_set1_ps(1.0f);
    __m256 a7 = _mm256_set1_ps(1.0f);

    unsigned long long vfma = 0;
    unsigned long long iters = 0;

    while (!atomic_load_explicit(&g_stop, memory_order_relaxed) &&
           now_sec() < g_stop_at) {

        /* Dense FMA burst: 4 loads -> 8 FMAs per 32 floats, hot in L1. */
        for (int s = 0; s < SWEEPS; s++) {
            for (int i = 0; i < HOT_FLOATS; i += 32) {
                __m256 x0 = _mm256_load_ps(w->hot + i);
                __m256 x1 = _mm256_load_ps(w->hot + i + 8);
                __m256 x2 = _mm256_load_ps(w->hot + i + 16);
                __m256 x3 = _mm256_load_ps(w->hot + i + 24);

                a0 = _mm256_fmadd_ps(x0, c1, d1);
                a1 = _mm256_fmadd_ps(x1, c1, d1);
                a2 = _mm256_fmadd_ps(x2, c1, d1);
                a3 = _mm256_fmadd_ps(x3, c1, d1);
                a4 = _mm256_fmadd_ps(x0, c2, d2);
                a5 = _mm256_fmadd_ps(x1, c2, d2);
                a6 = _mm256_fmadd_ps(x2, c2, d2);
                a7 = _mm256_fmadd_ps(x3, c2, d2);

                _mm256_store_ps(w->hot + i, a0);
                _mm256_store_ps(w->hot + i + 8, a1);
                _mm256_store_ps(w->hot + i + 16, a2);
                _mm256_store_ps(w->hot + i + 24, a3);
                vfma += 8;
            }
        }
        _mm256_store_ps(w->sink,
                        _mm256_add_ps(_mm256_add_ps(a4, a5),
                                      _mm256_add_ps(a6, a7)));

        /* Memory-pressure pass: stream 1 MiB per thread, RMW with FMA. */
        for (int i = 0; i < COLD_FLOATS; i += 32) {
            __m256 x0 = _mm256_load_ps(w->cold + i);
            __m256 x1 = _mm256_load_ps(w->cold + i + 8);
            __m256 x2 = _mm256_load_ps(w->cold + i + 16);
            __m256 x3 = _mm256_load_ps(w->cold + i + 24);

            _mm256_store_ps(w->cold + i,
                            _mm256_fmadd_ps(x0, c1, d1));
            _mm256_store_ps(w->cold + i + 8,
                            _mm256_fmadd_ps(x1, c1, d1));
            _mm256_store_ps(w->cold + i + 16,
                            _mm256_fmadd_ps(x2, c1, d1));
            _mm256_store_ps(w->cold + i + 24,
                            _mm256_fmadd_ps(x3, c1, d1));
            vfma += 4;
        }

        iters++;
        atomic_store_explicit(&w->vfma, vfma, memory_order_relaxed);
    }

    w->iters = iters;
    atomic_store_explicit(&w->vfma, vfma, memory_order_relaxed);
    return NULL;
}

/* ------------------------------------------------------------------ */
/* MSR / sysfs sampling helpers                                        */
/* ------------------------------------------------------------------ */

typedef struct {
    int      fd;
    uint64_t mperf;
    uint64_t aperf;
    uint64_t m0;
    uint64_t a0;
} msr_t;

static int msr_open(int cpu, msr_t *m) {
    char path[64];
    snprintf(path, sizeof(path), "/dev/cpu/%d/msr", cpu);
    m->fd = open(path, O_RDONLY);
    m->mperf = m->aperf = 0;
    m->m0 = m->a0 = 0;
    return m->fd >= 0;
}

static int msr_read(int fd, uint32_t reg, uint64_t *out) {
    return pread(fd, out, sizeof(*out), (off_t)reg) == (ssize_t)sizeof(*out);
}

static int msr_sample(msr_t *m, double base_mhz, double *mhz, double *duty) {
    uint64_t mv = 0, av = 0;
    if (m->fd < 0 || !msr_read(m->fd, 0xE7, &mv) || !msr_read(m->fd, 0xE8, &av))
        return 0;
    uint64_t dm = mv - m->mperf;
    uint64_t da = av - m->aperf;
    m->mperf = mv;
    m->aperf = av;
    if (!dm)
        return 0;
    double ratio = (double)da / (double)dm;
    if (mhz)
        *mhz = ratio * base_mhz;
    if (duty)
        *duty = ratio;
    return 1;
}

static int msr_total(const msr_t *m, double base_mhz, double *mhz) {
    uint64_t mm = 0, aa = 0;
    if (m->fd < 0 || !msr_read(m->fd, 0xE7, &mm) || !msr_read(m->fd, 0xE8, &aa))
        return 0;
    uint64_t dm = mm - m->m0;
    uint64_t da = aa - m->a0;
    if (!dm)
        return 0;
    *mhz = ((double)da / (double)dm) * base_mhz;
    return 1;
}

static int find_hwmon(const char *want, char *out, size_t outsz) {
    for (int i = 0; i < 32; i++) {
        char namep[128], name[64] = {0};
        snprintf(namep, sizeof(namep), "/sys/class/hwmon/hwmon%d/name", i);
        FILE *f = fopen(namep, "r");
        if (!f)
            continue;
        if (fgets(name, sizeof(name), f)) {
            name[strcspn(name, "\n")] = 0;
            if (!strcmp(name, want)) {
                snprintf(out, outsz, "/sys/class/hwmon/hwmon%d", i);
                fclose(f);
                return 0;
            }
        }
        fclose(f);
    }
    return -1;
}

static int read_int_file(const char *path, long *out) {
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    long v = -1;
    int ok = (fscanf(f, "%ld", &v) == 1);
    fclose(f);
    if (!ok)
        return -1;
    *out = v;
    return 0;
}

static double read_tctl_c(const char *dir) {
    char p[256];
    long v;
    snprintf(p, sizeof(p), "%s/temp1_input", dir);
    if (read_int_file(p, &v) < 0)
        return -1.0;
    return (double)v / 1000.0;
}

static long read_fan_rpm(const char *dir) {
    char p[256];
    long v;
    snprintf(p, sizeof(p), "%s/fan2_input", dir);
    if (read_int_file(p, &v) < 0)
        return -1;
    return v;
}

/* ------------------------------------------------------------------ */

static void usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s [-d seconds] [-l label] [--csv file] [--tctl dir]\n"
            "          [--fan dir] [--max-temp C] [--threads N] [--base-mhz MHz]\n",
            argv0);
}

int main(int argc, char **argv) {
    double duration = 60.0;
    double max_temp = 97.0;
    double base_mhz = BASE_MHZ;
    int nthreads = 0;
    const char *label = "run";
    const char *csv_path = NULL;
    char tctl_dir[256] = {0};
    char fan_dir[256] = {0};

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-d") || !strcmp(argv[i], "--duration")) {
            if (++i >= argc) { usage(argv[0]); return 1; }
            duration = atof(argv[i]);
        } else if (!strcmp(argv[i], "-l") || !strcmp(argv[i], "--label")) {
            if (++i >= argc) { usage(argv[0]); return 1; }
            label = argv[i];
        } else if (!strcmp(argv[i], "--csv")) {
            if (++i >= argc) { usage(argv[0]); return 1; }
            csv_path = argv[i];
        } else if (!strcmp(argv[i], "--tctl")) {
            if (++i >= argc) { usage(argv[0]); return 1; }
            snprintf(tctl_dir, sizeof(tctl_dir), "%s", argv[i]);
        } else if (!strcmp(argv[i], "--fan")) {
            if (++i >= argc) { usage(argv[0]); return 1; }
            snprintf(fan_dir, sizeof(fan_dir), "%s", argv[i]);
        } else if (!strcmp(argv[i], "--max-temp")) {
            if (++i >= argc) { usage(argv[0]); return 1; }
            max_temp = atof(argv[i]);
        } else if (!strcmp(argv[i], "--threads")) {
            if (++i >= argc) { usage(argv[0]); return 1; }
            nthreads = atoi(argv[i]);
        } else if (!strcmp(argv[i], "--base-mhz")) {
            if (++i >= argc) { usage(argv[0]); return 1; }
            base_mhz = atof(argv[i]);
        } else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }

    if (duration <= 0.0)
        duration = 60.0;

    if (!tctl_dir[0] && find_hwmon("k10temp", tctl_dir, sizeof(tctl_dir)) < 0)
        snprintf(tctl_dir, sizeof(tctl_dir), "/sys_hwmon/k10temp");
    if (!fan_dir[0]) {
        if (find_hwmon("it8772", fan_dir, sizeof(fan_dir)) < 0 &&
            find_hwmon("it87", fan_dir, sizeof(fan_dir)) < 0)
            snprintf(fan_dir, sizeof(fan_dir), "/sys_hwmon/it87");
    }

    cpu_set_t allowed, online;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        perror("sched_getaffinity");
        return 1;
    }
    /* /sys/devices/system/cpu/online is authoritative for hotplugged CPUs. */
    CPU_ZERO(&online);
    {
        FILE *f = fopen("/sys/devices/system/cpu/online", "r");
        char buf[512] = {0};
        if (f) {
            if (fgets(buf, sizeof(buf), f))
                buf[strcspn(buf, "\n")] = 0;
            fclose(f);
        }
        if (!buf[0])
            snprintf(buf, sizeof(buf), "0-%d", CPU_SETSIZE - 1);
        char *save = NULL;
        for (char *tok = strtok_r(buf, ",", &save); tok;
             tok = strtok_r(NULL, ",", &save)) {
            int lo = -1, hi = -1;
            if (sscanf(tok, "%d-%d", &lo, &hi) == 2) {
                for (int c = lo; c <= hi && c < CPU_SETSIZE; c++)
                    CPU_SET(c, &online);
            } else if (sscanf(tok, "%d", &lo) == 1 && lo >= 0 && lo < CPU_SETSIZE) {
                CPU_SET(lo, &online);
            }
        }
    }

    int cpus[MAX_CPUS];
    int ncpu = 0;
    for (int c = 0; c < CPU_SETSIZE && ncpu < MAX_CPUS; c++) {
        if (CPU_ISSET(c, &online) && CPU_ISSET(c, &allowed))
            cpus[ncpu++] = c;
    }
    if (nthreads <= 0 || nthreads > ncpu)
        nthreads = ncpu;
    if (nthreads <= 0) {
        fprintf(stderr, "no usable CPUs\n");
        return 1;
    }

    /* Open MSR fds before load starts. */
    msr_t msr[MAX_CPUS];
    int msr_ok = 1;
    for (int i = 0; i < nthreads; i++) {
        if (!msr_open(cpus[i], &msr[i]))
            msr_ok = 0;
    }
    if (msr_ok) {
        for (int i = 0; i < nthreads; i++) {
            if (!msr_sample(&msr[i], base_mhz, NULL, NULL))
                msr_ok = 0;
        }
        for (int i = 0; i < nthreads; i++) {
            msr[i].m0 = msr[i].mperf;
            msr[i].a0 = msr[i].aperf;
        }
    }

    pthread_t th[MAX_CPUS];
    worker_t w[MAX_CPUS];
    memset(w, 0, sizeof(w));

    for (int i = 0; i < nthreads; i++) {
        if (posix_memalign((void **)&w[i].hot, 64,
                           HOT_FLOATS * sizeof(float)) ||
            posix_memalign((void **)&w[i].cold, 64,
                           COLD_FLOATS * sizeof(float)) ||
            posix_memalign((void **)&w[i].sink, 64, 32 * sizeof(float))) {
            fprintf(stderr, "allocation failed\n");
            return 1;
        }
        for (int j = 0; j < HOT_FLOATS; j++)
            w[i].hot[j] = 1.0f;
        for (int j = 0; j < COLD_FLOATS; j++)
            w[i].cold[j] = 1.0f;
        memset(w[i].sink, 0, 32 * sizeof(float));
        w[i].cpu = cpus[i];
        atomic_init(&w[i].vfma, 0);
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    double t0 = now_sec();
    g_stop_at = t0 + duration;
    atomic_store(&g_stop, 0);

    for (int i = 0; i < nthreads; i++) {
        if (pthread_create(&th[i], NULL, worker_main, &w[i]) != 0) {
            fprintf(stderr, "pthread_create failed for CPU %d\n", cpus[i]);
            atomic_store(&g_stop, 1);
            nthreads = i;
            break;
        }
    }

    FILE *csv = NULL;
    if (csv_path) {
        csv = fopen(csv_path, "w");
        if (csv) {
            fprintf(csv, "elapsed_s,tctl_c,fan_rpm,eff_mhz_interval,"
                         "eff_mhz_min,eff_mhz_max,gflops_cum,vector_fma\n");
            fflush(csv);
        }
    }

    printf("# bench_avx2 label=%s threads=%d duration=%.1fs msr=%s tctl=%s fan=%s\n",
           label, nthreads, duration, msr_ok ? "on" : "off", tctl_dir, fan_dir);
    fflush(stdout);

    double temp_sum = 0.0, temp_max = -1.0;
    int samples = 0;
    int ticks = 0;
    int thermal_abort = 0;
    long fan_max = -1;

    enum { HIST_MAX = 4096 };
    static double hist_t[HIST_MAX], hist_temp[HIST_MAX];
    static double hist_eff[HIST_MAX], hist_gflops[HIST_MAX];
    int hist_n = 0;

    while (!atomic_load(&g_stop)) {
        double target = t0 + (double)(ticks + 1);
        double now = now_sec();
        if (now < target) {
            struct timespec ts;
            double d = target - now;
            ts.tv_sec = (time_t)d;
            ts.tv_nsec = (long)((d - (double)ts.tv_sec) * 1e9);
            nanosleep(&ts, NULL);
            continue;
        }
        ticks++;
        double elapsed = now - t0;
        if (elapsed >= duration)
            break;

        double temp = read_tctl_c(tctl_dir);
        long rpm = read_fan_rpm(fan_dir);
        if (rpm > fan_max)
            fan_max = rpm;
        if (temp >= 0.0) {
            temp_sum += temp;
            samples++;
            if (temp > temp_max)
                temp_max = temp;
            if (temp > max_temp) {
                printf("!! Tctl %.1fC > %.1fC max, aborting load\n", temp, max_temp);
                thermal_abort = 1;
                atomic_store(&g_stop, 1);
            }
        }

        double emin = 1e9, emax = 0.0, eavg = 0.0;
        int enclk = 0;
        if (msr_ok) {
            for (int i = 0; i < nthreads; i++) {
                double mhz = 0.0;
                if (msr_sample(&msr[i], base_mhz, &mhz, NULL)) {
                    if (mhz < emin) emin = mhz;
                    if (mhz > emax) emax = mhz;
                    eavg += mhz;
                    enclk++;
                }
            }
            if (enclk)
                eavg /= enclk;
            else
                emin = emax = eavg = 0.0;
        }

        unsigned long long vfma = 0;
        for (int i = 0; i < nthreads; i++)
            vfma += atomic_load_explicit(&w[i].vfma, memory_order_relaxed);
        double gflops = (double)vfma * FLOPS_PER_FMA / elapsed / 1e9;

        if (msr_ok)
            printf("[%5.1fs] Tctl=%5.1fC Fan=%4ldRPM EffClk=%7.1fMHz "
                   "(%.1f..%.1f) GFLOPS=%7.1f\n",
                   elapsed, temp, rpm, eavg, emin, emax, gflops);
        else
            printf("[%5.1fs] Tctl=%5.1fC Fan=%4ldRPM GFLOPS=%7.1f\n",
                   elapsed, temp, rpm, gflops);
        fflush(stdout);

        if (csv) {
            fprintf(csv, "%.1f,%.1f,%ld,%.1f,%.1f,%.1f,%.1f,%llu\n",
                    elapsed, temp, rpm, eavg,
                    (enclk ? emin : 0.0), (enclk ? emax : 0.0),
                    gflops, vfma);
            fflush(csv);
        }
        if (hist_n < HIST_MAX) {
            hist_t[hist_n] = elapsed;
            hist_temp[hist_n] = temp;
            hist_eff[hist_n] = eavg;
            hist_gflops[hist_n] = gflops;
            hist_n++;
        }
    }

    atomic_store(&g_stop, 1);
    for (int i = 0; i < nthreads; i++)
        pthread_join(th[i], NULL);
    double t1 = now_sec();
    double dur = t1 - t0;
    if (dur <= 0.0)
        dur = 1e-9;

    double final_emin = 1e9, final_emax = 0.0, final_eavg = 0.0;
    int final_n = 0;
    if (msr_ok) {
        for (int i = 0; i < nthreads; i++) {
            double mhz = 0.0;
            if (msr_total(&msr[i], base_mhz, &mhz)) {
                if (mhz < final_emin) final_emin = mhz;
                if (mhz > final_emax) final_emax = mhz;
                final_eavg += mhz;
                final_n++;
            }
        }
        if (final_n)
            final_eavg /= final_n;
        else
            final_emin = final_emax = final_eavg = 0.0;
    }

    unsigned long long vfma = 0, iters = 0;
    for (int i = 0; i < nthreads; i++) {
        vfma += atomic_load(&w[i].vfma);
        iters += w[i].iters;
    }
    double gflops = (double)vfma * FLOPS_PER_FMA / dur / 1e9;
    double temp_avg = samples ? temp_sum / samples : -1.0;

    double ss_t = 0.0, ss_e = 0.0, ss_g = 0.0;
    int ss_n = 0;
    for (int i = 0; i < hist_n; i++) {
        if (hist_t[i] >= dur * 0.5) {
            ss_t += hist_temp[i];
            ss_e += hist_eff[i];
            ss_g += hist_gflops[i];
            ss_n++;
        }
    }
    if (ss_n) {
        ss_t /= ss_n;
        ss_e /= ss_n;
        ss_g /= ss_n;
    }

    printf("RESULT label=%s threads=%d duration_s=%.2f tctl_avg_c=%.1f "
           "tctl_max_c=%.1f fan_rpm_max=%ld eff_mhz_avg=%.1f eff_mhz_min=%.1f "
           "eff_mhz_max=%.1f gflops_avg=%.1f ss_tctl_avg_c=%.1f ss_eff_mhz_avg=%.1f "
           "ss_gflops_avg=%.1f vector_fma=%llu outer_iters=%llu "
           "msr_ok=%d thermal_abort=%d\n",
           label, nthreads, dur,
           temp_avg, temp_max, fan_max,
           final_eavg, (final_n ? final_emin : 0.0), (final_n ? final_emax : 0.0),
           gflops, (ss_n ? ss_t : -1.0), (ss_n ? ss_e : 0.0), (ss_n ? ss_g : 0.0),
           vfma, iters, msr_ok ? 1 : 0, thermal_abort);
    fflush(stdout);

    if (csv)
        fclose(csv);
    for (int i = 0; i < nthreads; i++) {
        free(w[i].hot);
        free(w[i].cold);
        free(w[i].sink);
        if (msr[i].fd >= 0)
            close(msr[i].fd);
    }

    return thermal_abort ? 2 : 0;
}
