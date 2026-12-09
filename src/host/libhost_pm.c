/*
 * libhost_pm.c — High-speed Host pagemap bitmap scanner & selective process_madvise(MADV_PAGEOUT)
 * helper for PhaseTiering v3.2.
 *
 * Note on Linux shmem (memfd:ch_ram): swapped shmem entries live in the memfd address_space xarray
 * rather than VMM PTE swap entries (so pagemap bit 62 is 0 for swapped shmem). Therefore:
 *  - pm_snapshot_present() snapshots pagemap bit 63 (Present).
 *  - pm_filter_and_pageout() records exact advised PFNs into advised_bm.
 *  - pm_diff_evicted() computes (before_pres & ~after_pres) [& mask_bm], isolating 100% genuine
 *    evictions from asynchronous free_page_reporting hole punches.
 */

#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif

#ifndef __NR_process_madvise
#define __NR_process_madvise 440
#endif

#define PAGE_SIZE  4096ULL
#define CHUNK_PGS  65536U

static inline int bm_get(const uint8_t *bm, uint64_t pfn) {
    return (bm[pfn >> 3] >> (pfn & 7)) & 1;
}

static inline void bm_set(uint8_t *bm, uint64_t pfn) {
    bm[pfn >> 3] |= (uint8_t)(1U << (pfn & 7));
}

int64_t pm_snapshot_present(int pm_fd,
                            const uint64_t *z_gpa_lo,
                            const uint64_t *z_gpa_hi,
                            const uint64_t *z_hva_lo,
                            int n_zones,
                            uint8_t *present_bm,
                            uint64_t max_pfn) {
    size_t bm_bytes = (size_t)((max_pfn + 7ULL) >> 3);
    memset(present_bm, 0, bm_bytes);

    uint64_t *buf = malloc(CHUNK_PGS * sizeof(uint64_t));
    if (!buf) return -1;

    int64_t total_present = 0;
    for (int z = 0; z < n_zones; z++) {
        uint64_t pfn_lo = z_gpa_lo[z] >> 12;
        uint64_t pfn_hi = z_gpa_hi[z] >> 12;
        if (pfn_hi > max_pfn) pfn_hi = max_pfn;
        uint64_t hva_vpn_base = z_hva_lo[z] >> 12;
        uint64_t cur = pfn_lo;
        while (cur < pfn_hi) {
            uint64_t cnt = pfn_hi - cur;
            if (cnt > CHUNK_PGS) cnt = CHUNK_PGS;
            uint64_t hva_vpn = hva_vpn_base + (cur - pfn_lo);
            ssize_t got = pread(pm_fd, buf, cnt * sizeof(uint64_t), (off_t)(hva_vpn * sizeof(uint64_t)));
            if (got <= 0) break;
            uint64_t n = (uint64_t)got / sizeof(uint64_t);
            for (uint64_t i = 0; i < n; i++) {
                if ((buf[i] >> 63) & 1ULL) {
                    bm_set(present_bm, cur + i);
                    total_present++;
                }
            }
            cur += n;
        }
    }
    free(buf);
    return total_present;
}

uint32_t pm_diff_evicted(const uint8_t *before_pres,
                         const uint8_t *after_pres,
                         const uint8_t *mask_bm,
                         uint64_t max_pfn,
                         uint32_t *out_pfns,
                         uint32_t max_out) {
    uint32_t total = 0;
    size_t n_bytes = (size_t)((max_pfn + 7ULL) >> 3);
    for (size_t b = 0; b < n_bytes; b++) {
        uint8_t diff = (uint8_t)(before_pres[b] & (uint8_t)(~after_pres[b]));
        if (mask_bm) diff &= mask_bm[b];
        if (!diff) continue;
        while (diff) {
            int bit = __builtin_ctz((unsigned int)diff);
            uint64_t pfn = ((uint64_t)b << 3) + (uint64_t)bit;
            if (pfn < max_pfn) {
                if (total < max_out) {
                    out_pfns[total] = (uint32_t)pfn;
                }
                total++;
            }
            diff &= (uint8_t)(diff - 1U);
        }
    }
    return total;
}

uint32_t pm_check_refaults(const uint32_t *evicted_pfns,
                           uint32_t n_evicted,
                           const uint8_t *now_pres,
                           uint8_t *seen_flags,
                           uint8_t *protect_cur_bm,
                           uint32_t *out_new_prot) {
    uint32_t total_seen = 0;
    uint32_t new_prot = 0;
    for (uint32_t i = 0; i < n_evicted; i++) {
        uint32_t pfn = evicted_pfns[i];
        int is_pres = bm_get(now_pres, pfn);
        if (is_pres) {
            if (seen_flags) seen_flags[i] = 1;
            if (protect_cur_bm && !bm_get(protect_cur_bm, pfn)) {
                bm_set(protect_cur_bm, pfn);
                new_prot++;
            }
        }
        if (seen_flags) {
            if (seen_flags[i]) total_seen++;
        } else if (is_pres) {
            total_seen++;
        }
    }
    if (out_new_prot) *out_new_prot = new_prot;
    return total_seen;
}

static int flush_iovs(int pidfd, struct iovec *iovs, int cnt, uint64_t *advised_bytes) {
    if (cnt <= 0) return 0;
    ssize_t rc = syscall(__NR_process_madvise, pidfd, iovs, (size_t)cnt, MADV_PAGEOUT, 0U);
    if (rc > 0) {
        *advised_bytes += (uint64_t)rc;
        return 0;
    }
    return (rc < 0) ? -errno : 0;
}

int pm_filter_and_pageout(int pidfd,
                          const uint64_t *z_gpa_lo,
                          const uint64_t *z_gpa_hi,
                          const uint64_t *z_hva_lo,
                          int n_zones,
                          const uint64_t *gpa_len_pairs,
                          uint32_t n_ranges,
                          const uint8_t *present_bm,
                          const uint8_t *prot_cur_bm,
                          const uint8_t *prot_prev_bm,
                          uint8_t *advised_bm,
                          uint64_t max_pfn,
                          uint32_t target_pages,
                          uint32_t *out_advised_pages,
                          uint32_t *out_skipped_absent,
                          uint32_t *out_skipped_prot,
                          uint32_t *out_syscalls) {
    if (advised_bm) {
        memset(advised_bm, 0, (size_t)((max_pfn + 7ULL) >> 3));
    }
    struct iovec iovs[1024];
    int n_iov = 0;
    uint32_t queued_pages = 0;
    uint32_t skip_absent = 0;
    uint32_t skip_prot = 0;
    uint32_t syscalls = 0;
    uint64_t advised_bytes = 0;
    int last_err = 0;

    for (uint32_t r = 0; r < n_ranges && queued_pages < target_pages; r++) {
        uint64_t gpa = gpa_len_pairs[2 * r];
        uint64_t len = gpa_len_pairs[2 * r + 1];
        uint64_t end = gpa + len;

        while (gpa < end && queued_pages < target_pages) {
            int zidx = -1;
            for (int z = 0; z < n_zones; z++) {
                if (gpa >= z_gpa_lo[z] && gpa < z_gpa_hi[z]) {
                    zidx = z;
                    break;
                }
            }
            if (zidx < 0) break;
            uint64_t z_end = end < z_gpa_hi[zidx] ? end : z_gpa_hi[zidx];
            uint64_t pfn = gpa >> 12;
            uint64_t pfn_end = z_end >> 12;
            if (pfn_end > max_pfn) pfn_end = max_pfn;

            while (pfn < pfn_end && queued_pages < target_pages) {
                if (!bm_get(present_bm, pfn)) {
                    skip_absent++;
                    pfn++;
                    continue;
                }
                int is_prot = (prot_cur_bm && bm_get(prot_cur_bm, pfn)) ||
                              (prot_prev_bm && bm_get(prot_prev_bm, pfn));
                if (is_prot) {
                    skip_prot++;
                    pfn++;
                    continue;
                }
                uint64_t run_start = pfn;
                while (pfn < pfn_end && queued_pages < target_pages) {
                    if (!bm_get(present_bm, pfn)) break;
                    if ((prot_cur_bm && bm_get(prot_cur_bm, pfn)) ||
                        (prot_prev_bm && bm_get(prot_prev_bm, pfn))) break;
                    if (advised_bm) bm_set(advised_bm, pfn);
                    pfn++;
                    queued_pages++;
                }
                uint64_t run_pages = pfn - run_start;
                uint64_t hva = z_hva_lo[zidx] + ((run_start << 12) - z_gpa_lo[zidx]);
                uint64_t rbytes = run_pages << 12;

                if (n_iov > 0 && (uint64_t)(uintptr_t)iovs[n_iov - 1].iov_base + iovs[n_iov - 1].iov_len == hva) {
                    iovs[n_iov - 1].iov_len += rbytes;
                } else {
                    if (n_iov == 1024) {
                        int err = flush_iovs(pidfd, iovs, n_iov, &advised_bytes);
                        if (err < 0) last_err = err;
                        syscalls++;
                        n_iov = 0;
                    }
                    iovs[n_iov].iov_base = (void *)(uintptr_t)hva;
                    iovs[n_iov].iov_len = rbytes;
                    n_iov++;
                }
            }
            gpa = z_end;
        }
    }

    if (n_iov > 0) {
        int err = flush_iovs(pidfd, iovs, n_iov, &advised_bytes);
        if (err < 0) last_err = err;
        syscalls++;
    }

    if (out_advised_pages) *out_advised_pages = (uint32_t)(advised_bytes >> 12);
    if (out_skipped_absent) *out_skipped_absent = skip_absent;
    if (out_skipped_prot) *out_skipped_prot = skip_prot;
    if (out_syscalls) *out_syscalls = syscalls;
    return last_err;
}
