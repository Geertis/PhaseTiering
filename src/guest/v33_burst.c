/*
 * v33_burst.c — Ultra-fast multi-threaded realistic-entropy memory burst injector
 * for PhaseTiering v3.3 adversarial zero-OOM verification.
 *
 * Usage: v33_burst <total_mib> <hold_ms> <n_threads>
 */

#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define PAGE_SIZE 4096ULL
#define MIB       (1024ULL * 1024ULL)

struct worker_arg {
    uint8_t *base;
    size_t   len;
    uint32_t seed;
    uint64_t checksum;
};

static uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void *worker_fn(void *arg) {
    struct worker_arg *w = (struct worker_arg *)arg;
    uint64_t state = 0x9e3779b97f4a7c15ULL ^ (uint64_t)w->seed;
    uint64_t acc = 0;
    /* Realistic ~2.5-3.5x compressible pattern (prevents zstd zero-page cheating while staying fast) */
    uint8_t pat[PAGE_SIZE];
    for (size_t k = 0; k < PAGE_SIZE; k++) {
        if (k < 2560) {
            pat[k] = (uint8_t)((k * 37 + w->seed) & 0xFF);
        } else {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            pat[k] = (uint8_t)(state >> 56);
        }
    }
    size_t n_pages = w->len / PAGE_SIZE;
    for (size_t p = 0; p < n_pages; p++) {
        uint8_t *pg = w->base + p * PAGE_SIZE;
        memcpy(pg, pat, PAGE_SIZE);
        /* Stamp unique page header + tail so pages are distinct and non-KSM-mergeable */
        uint64_t tag = ((uint64_t)w->seed << 32) ^ (uint64_t)p ^ 0xA55A5AA5ULL;
        memcpy(pg, &tag, sizeof(tag));
        memcpy(pg + 2600, &tag, sizeof(tag));
        acc ^= pg[0] ^ pg[2600];
    }
    w->checksum = acc;
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <total_mib> <hold_ms> <n_threads>\n", argv[0]);
        return 2;
    }
    size_t total_mib = (size_t)strtoull(argv[1], NULL, 10);
    int hold_ms = atoi(argv[2]);
    int n_thr = atoi(argv[3]);
    if (n_thr < 1) n_thr = 1;
    if (n_thr > 16) n_thr = 16;

    size_t total_bytes = total_mib * MIB;
    uint64_t t0 = mono_ns();
    uint8_t *buf = mmap(NULL, total_bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) {
        perror("mmap");
        return 1;
    }

    pthread_t tids[16];
    struct worker_arg args[16];
    size_t chunk = (total_bytes / (size_t)n_thr) & ~(PAGE_SIZE - 1ULL);
    for (int i = 0; i < n_thr; i++) {
        args[i].base = buf + (size_t)i * chunk;
        args[i].len = (i == n_thr - 1) ? (total_bytes - (size_t)i * chunk) : chunk;
        args[i].seed = (uint32_t)(getpid() * 31 + i * 977 + 17);
        args[i].checksum = 0;
        pthread_create(&tids[i], NULL, worker_fn, &args[i]);
    }
    uint64_t chk = 0;
    for (int i = 0; i < n_thr; i++) {
        pthread_join(tids[i], NULL);
        chk ^= args[i].checksum;
    }
    double alloc_s = (double)(mono_ns() - t0) / 1e9;
    if (hold_ms > 0) {
        usleep((useconds_t)hold_ms * 1000U);
    }
    /* Verify integrity on 1 sample every 64 pages before unmap */
    size_t n_pages = total_bytes / PAGE_SIZE;
    uint64_t verify = 0;
    for (size_t p = 0; p < n_pages; p += 64) {
        verify ^= buf[p * PAGE_SIZE];
    }
    munmap(buf, total_bytes);
    double total_s = (double)(mono_ns() - t0) / 1e9;
    double bw = alloc_s > 1e-6 ? ((double)total_mib / alloc_s) : 0.0;
    printf("{\"mib\": %zu, \"threads\": %d, \"alloc_s\": %.4f, \"total_s\": %.4f, \"bw_mibs\": %.1f, \"chk\": %llu, \"verify\": %llu}\n",
           total_mib, n_thr, alloc_s, total_s, bw,
           (unsigned long long)chk, (unsigned long long)verify);
    return 0;
}
