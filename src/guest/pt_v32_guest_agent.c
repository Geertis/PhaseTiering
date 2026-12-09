/*
 * pt_v32_guest_agent.c — Lightweight Guest-side Agent phase relay & page semantic scanner.
 *
 * - Listens on Unix socket (/mnt/workload/tmp/controller.sock) for replay_agentcgroup.py
 *   start/end tool boundary events and replies IMMEDIATELY with {"preferred_node":0}\n
 *   before scanning (zero added latency on tool start/end critical path).
 * - Listens on TCP 0.0.0.0:9753 for the Host v3.2 coordinator:
 *     * Streams real-time "EV START <call_id> <mono_ns>" and "EV END <call_id> <mono_ns>"
 *     * Serves "SCAN <mode> <max_pages>" where mode in {v32, short500, chrono}:
 *         - v32:      Agent cross-call semantic hierarchy:
 *                     Tier 0 (silent Guest OS / boot kernel / daemon)
 *                  -> Tier 1 (one-shot cold workload pages: !KPF_ACTIVE & mapped_calls <= 1)
 *                  -> Tier 2 (stale single-call pages, gap > 2, or stale multi-call gap > 10)
 *                     Protects Tier 3 (cross-call hot: mapped_calls >= 2 recent, OR
 *                     Inactive->Active promoted in a later call, OR newly born Active grace<=2).
 *         - short500: Traditional 500ms short-window coldness (untouched >= 500ms -> evict).
 *         - chrono:   Traditional Guest Inactive-LRU (!ACTIVE && !REFERENCED -> !ACTIVE -> non-LRU;
 *                     protects ACTIVE).
 * - Uses only standard Linux procfs (/proc/iomem, /proc/kpageflags, /proc/kpagecgroup,
 *   /proc/<pid>/pagemap); zero Guest kernel rebuild required.
 */

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define PAGE_SIZE       4096ULL
#define MAX_RAM_RANGES  32
#define CHUNK_PFNS      65536U

/* From linux/kernel-page-flags.h */
#define KPF_REFERENCED  (1ULL << 2)
#define KPF_LRU         (1ULL << 5)
#define KPF_ACTIVE      (1ULL << 6)
#define KPF_SLAB        (1ULL << 7)
#define KPF_BUDDY       (1ULL << 10)
#define KPF_UNEVICTABLE (1ULL << 18)
#define KPF_MLOCKED     (1ULL << 19)
#define KPF_NOPAGE      (1ULL << 20)

/* Per-PFN metadata flags */
#define F_WAS_BUDDY      (1U << 0)
#define F_WAS_ACTIVE     (1U << 1)
#define F_PROMOTED_XCALL (1U << 2)

struct ram_range {
    uint64_t pfn_lo;
    uint64_t pfn_hi;
};

/* 8 bytes per PFN (~14 MiB for 6 GiB Guest RAM) */
struct pfn_meta {
    uint16_t birth_call;       /* call_id when page transitioned buddy -> allocated (0 = boot OS) */
    uint16_t last_mapped_call; /* last call_id seen mapped in /agent-workload PID pagemap */
    uint8_t  mapped_calls;     /* distinct call count seen mapped in /agent-workload */
    uint8_t  flags;            /* F_WAS_BUDDY | F_WAS_ACTIVE | F_PROMOTED_XCALL */
    uint16_t last_500ms;       /* 100ms tick mod 65536 when last seen freshly alloc/mapped */
};

struct gpa_range {
    uint64_t gpa;
    uint64_t len;
};

static struct ram_range g_ram[MAX_RAM_RANGES];
static int g_n_ram = 0;
static uint64_t g_max_pfn = 0;
static struct pfn_meta *g_meta = NULL;

static uint64_t *g_kflags_buf = NULL;
static uint64_t *g_kcg_buf = NULL;
static uint32_t *g_tier_pfns[4] = {NULL, NULL, NULL, NULL};
static uint32_t g_tier_cap = 0;

static uint16_t g_call_id = 0;
static int g_in_active = 0;
static uint64_t g_wl_cg_ino = 0;

static int g_kflags_fd = -1;
static int g_kcg_fd = -1;
static int g_host_fd = -1;

static uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint16_t mono_100ms(void) {
    return (uint16_t)((mono_ns() / 100000000ULL) & 0xFFFFULL);
}

static void refresh_wl_ino(void) {
    struct stat st;
    if (stat("/sys/fs/cgroup/agent-workload", &st) == 0) {
        g_wl_cg_ino = (uint64_t)st.st_ino;
    }
}

static int parse_iomem(void) {
    FILE *f = fopen("/proc/iomem", "r");
    if (!f) return -1;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (!strstr(line, ": System RAM")) continue;
        unsigned long long lo = 0, hi = 0;
        if (sscanf(line, " %llx-%llx :", &lo, &hi) == 2) {
            uint64_t p_lo = lo >> 12;
            uint64_t p_hi = (hi + 1) >> 12;
            if (p_lo < 256) p_lo = 256; /* skip low 1 MiB */
            if (p_hi > p_lo && g_n_ram < MAX_RAM_RANGES) {
                g_ram[g_n_ram].pfn_lo = p_lo;
                g_ram[g_n_ram].pfn_hi = p_hi;
                g_n_ram++;
                if (p_hi > g_max_pfn) g_max_pfn = p_hi;
            }
        }
    }
    fclose(f);
    return g_n_ram > 0 ? 0 : -1;
}

static inline void mark_pfn_mapped(uint64_t pfn, uint16_t cid, uint16_t now100) {
    if (pfn >= g_max_pfn) return;
    struct pfn_meta *m = &g_meta[pfn];
    m->last_500ms = now100;
    if (cid > 0 && m->last_mapped_call != cid) {
        m->last_mapped_call = cid;
        if (m->mapped_calls < 255) m->mapped_calls++;
    }
}

/* Scan mapped user pages of live PIDs inside /sys/fs/cgroup/agent-workload */
static void sample_workload_pids(uint16_t cid) {
    FILE *pf = fopen("/sys/fs/cgroup/agent-workload/cgroup.procs", "r");
    if (!pf) return;
    uint16_t now100 = mono_100ms();
    int pid = 0;
    uint64_t *pm_buf = g_kflags_buf; /* reuse 512 KiB buffer */
    while (fscanf(pf, "%d", &pid) == 1) {
        char mpath[64], ppath[64], line[512];
        snprintf(mpath, sizeof(mpath), "/proc/%d/maps", pid);
        snprintf(ppath, sizeof(ppath), "/proc/%d/pagemap", pid);
        FILE *mf = fopen(mpath, "r");
        int pmfd = open(ppath, O_RDONLY);
        if (mf && pmfd >= 0) {
            while (fgets(line, sizeof(line), mf)) {
                unsigned long long va_lo = 0, va_hi = 0;
                char perms[8] = {0};
                if (sscanf(line, "%llx-%llx %7s", &va_lo, &va_hi, perms) != 3) continue;
                if (perms[0] != 'r') continue;
                uint64_t vpn = va_lo >> 12;
                uint64_t end_vpn = va_hi >> 12;
                while (vpn < end_vpn) {
                    uint64_t cnt = end_vpn - vpn;
                    if (cnt > CHUNK_PFNS) cnt = CHUNK_PFNS;
                    ssize_t got = pread(pmfd, pm_buf, cnt * sizeof(uint64_t), (off_t)(vpn * sizeof(uint64_t)));
                    if (got <= 0) break;
                    uint64_t n = (uint64_t)got / sizeof(uint64_t);
                    for (uint64_t i = 0; i < n; i++) {
                        uint64_t e = pm_buf[i];
                        if ((e >> 63) & 1ULL) {
                            uint64_t pfn = e & ((1ULL << 55) - 1ULL);
                            mark_pfn_mapped(pfn, cid, now100);
                        }
                    }
                    vpn += n;
                }
            }
        }
        if (mf) fclose(mf);
        if (pmfd >= 0) close(pmfd);
    }
    fclose(pf);
}

/*
 * Scan /proc/kpageflags to track:
 *  - buddy <-> allocated transitions (birth_call)
 *  - !KPF_ACTIVE -> KPF_ACTIVE promotions in a later call (F_PROMOTED_XCALL: true cross-call file reuse!)
 *  - Avoids sticky KPF_REFERENCED pollution under zero-Guest-reclaim fixed RAM.
 */
static void update_kpage_history(uint16_t cid, int is_call_end) {
    refresh_wl_ino();
    uint16_t now100 = mono_100ms();
    for (int r = 0; r < g_n_ram; r++) {
        uint64_t cur = g_ram[r].pfn_lo;
        uint64_t hi = g_ram[r].pfn_hi;
        while (cur < hi) {
            uint64_t cnt = hi - cur;
            if (cnt > CHUNK_PFNS) cnt = CHUNK_PFNS;
            ssize_t rf = pread(g_kflags_fd, g_kflags_buf, cnt * 8, (off_t)(cur * 8));
            if (rf <= 0) break;
            uint64_t n = (uint64_t)rf / 8;
            for (uint64_t i = 0; i < n; i++) {
                uint64_t fl = g_kflags_buf[i];
                uint64_t pfn = cur + i;
                struct pfn_meta *m = &g_meta[pfn];
                if ((fl & KPF_NOPAGE) || (fl & KPF_BUDDY)) {
                    m->flags = F_WAS_BUDDY;
                    m->birth_call = 0;
                    m->last_mapped_call = 0;
                    m->mapped_calls = 0;
                    m->last_500ms = 0;
                    continue;
                }
                int newly_alloc = (m->flags & F_WAS_BUDDY) != 0;
                int prev_active = (m->flags & F_WAS_ACTIVE) != 0;
                int is_act = (fl & KPF_ACTIVE) != 0;
                if (newly_alloc) {
                    m->flags &= (uint8_t)~F_WAS_BUDDY;
                    m->birth_call = cid;
                    m->last_500ms = now100;
                    if (is_act) {
                        m->flags |= F_WAS_ACTIVE;
                    }
                } else if (!prev_active && is_act) {
                    m->flags |= F_WAS_ACTIVE;
                    m->last_500ms = now100;
                    if (is_call_end && cid > 0 && cid > m->birth_call) {
                        m->flags |= F_PROMOTED_XCALL;
                    }
                }
            }
            cur += n;
        }
    }
}

static int send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t n = send(fd, p, len, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        p += n;
        len -= (size_t)n;
    }
    return 0;
}

static void notify_host_event(const char *ev, uint16_t cid) {
    if (g_host_fd < 0) return;
    char msg[128];
    int n = snprintf(msg, sizeof(msg), "EV %s %u %llu\n", ev, (unsigned)cid, (unsigned long long)mono_ns());
    if (send_all(g_host_fd, msg, (size_t)n) < 0) {
        close(g_host_fd);
        g_host_fd = -1;
    }
}

/* Produce compacted GPA ranges ordered coldest-first according to requested policy mode */
static void handle_scan_cmd(int fd, const char *mode, uint32_t max_pages) {
    uint64_t t0 = mono_ns();
    refresh_wl_ino();
    uint16_t now100 = mono_100ms();
    uint32_t t_cnt[4] = {0, 0, 0, 0};
    uint32_t t4_prot = 0;

    int is_v32 = (strcmp(mode, "v32") == 0);
    int is_short = (strcmp(mode, "short500") == 0);
    int is_chrono = (strcmp(mode, "chrono") == 0);

    for (int r = 0; r < g_n_ram; r++) {
        uint64_t cur = g_ram[r].pfn_lo;
        uint64_t hi = g_ram[r].pfn_hi;
        while (cur < hi) {
            uint64_t cnt = hi - cur;
            if (cnt > 4096U) cnt = 4096U;
            ssize_t rf = pread(g_kflags_fd, g_kflags_buf, cnt * 8, (off_t)(cur * 8));
            if (rf <= 0) break;
            uint64_t n = (uint64_t)rf / 8;
            /* Fast skip: ~85% of 16 MiB chunks in 6 GiB Guest are 100% free Buddy/Nopage */
            int any_used = 0;
            for (uint64_t i = 0; i < n; i++) {
                if ((g_kflags_buf[i] & (KPF_NOPAGE | KPF_BUDDY | KPF_UNEVICTABLE | KPF_MLOCKED)) == 0) {
                    any_used = 1;
                    break;
                }
            }
            if (!any_used) {
                cur += n;
                continue;
            }
            if (is_v32) {
                ssize_t rc = pread(g_kcg_fd, g_kcg_buf, n * 8, (off_t)(cur * 8));
                if (rc <= 0) break;
                uint64_t nc = (uint64_t)rc / 8;
                if (nc < n) n = nc;
            }
            for (uint64_t i = 0; i < n; i++) {
                uint64_t fl = g_kflags_buf[i];
                if ((fl & (KPF_NOPAGE | KPF_BUDDY | KPF_UNEVICTABLE | KPF_MLOCKED)) != 0)
                    continue;
                uint64_t pfn = cur + i;
                struct pfn_meta *m = &g_meta[pfn];
                int in_wl = (is_v32 && g_wl_cg_ino != 0 && g_kcg_buf[i] == g_wl_cg_ino);
                int is_act = (fl & KPF_ACTIVE) != 0;
                int is_ref = (fl & KPF_REFERENCED) != 0;
                int is_lru = (fl & KPF_LRU) != 0;
                int promoted = (m->flags & F_PROMOTED_XCALL) != 0;
                uint16_t map_gap = (g_call_id >= m->last_mapped_call) ? (uint16_t)(g_call_id - m->last_mapped_call) : 0;
                uint16_t birth_gap = (g_call_id >= m->birth_call) ? (uint16_t)(g_call_id - m->birth_call) : 0;

                int tier = -1;
                if (is_v32) {
                    /*
                     * v3.2 5-Tier Agent Cross-Call Semantic Hierarchy (strict coldest -> hottest, Iso-DRAM):
                     * Tier 4 (PROTECTED core, kept inside wait_target_mib):
                     *   - Verified cross-call mapped pages (mapped_calls >= 2 & map_gap <= 12)
                     *   - Verified cross-call file cache (F_PROMOTED_XCALL: Inactive->Active in a later call)
                     * Tier 0 (evict 1st): Silent Guest OS / boot kernel / slab (!in_wl & !ACTIVE & never mapped)
                     * Tier 1 (evict 2nd): Proven stale one-shot workload pages (in_wl & !ACTIVE & mapped_calls <= 1 & birth_gap >= 2)
                     * Tier 2 (evict 3rd): Stale single-call Active / non-workload Active / stale multi-call (birth_gap >= 2)
                     * Tier 3 (evict 4th): Fresh probation workload pages from last 0..1 calls (preserves Read->Edit->Test locality
                     *                     when Tiers 0..2 suffice, while allowing Iso-DRAM convergence to wait_target_mib!)
                     */
                    int is_slab = (fl & KPF_SLAB) != 0;
                    int is_t4 = 0;
                    if (m->mapped_calls >= 2 && map_gap <= 12) {
                        is_t4 = 1;
                    } else if (in_wl && promoted) {
                        is_t4 = 1;
                    } else if (in_wl && is_act && m->birth_call > 0 && birth_gap <= 2) {
                        is_t4 = 1;
                    }

                    if (is_t4) {
                        t4_prot++;
                        tier = -1;
                    } else if (!in_wl && !is_act && !is_slab && m->mapped_calls == 0 && !promoted) {
                        tier = 0;
                    } else if (in_wl && !is_act && m->mapped_calls <= 1 && birth_gap >= 1) {
                        tier = 1;
                    } else if (birth_gap >= 2 || !in_wl) {
                        tier = 2;
                    } else {
                        tier = 3;
                    }
                } else if (is_short) {
                    uint16_t age100 = (uint16_t)(now100 - m->last_500ms);
                    if (age100 >= 5) {
                        tier = 0;
                    } else {
                        t4_prot++;
                        tier = -1;
                    }
                } else if (is_chrono) {
                    if (is_lru && !is_act && !is_ref) {
                        tier = 0;
                    } else if (is_lru && !is_act) {
                        tier = 1;
                    } else if (!is_act) {
                        tier = 2;
                    } else {
                        t4_prot++;
                        tier = -1;
                    }
                }

                if (tier >= 0 && tier < 4 && t_cnt[tier] < g_tier_cap) {
                    g_tier_pfns[tier][t_cnt[tier]++] = (uint32_t)pfn;
                }
            }
            cur += n;
        }
    }

    /* Merge selected PFNs (Tier 0 -> Tier 1 -> Tier 2 -> Tier 3) up to max_pages into contiguous GPA ranges */
    uint32_t budget = max_pages;
    uint32_t out_pages = 0;
    uint32_t used_t[4] = {0, 0, 0, 0};
    size_t max_ranges = 65536;
    struct gpa_range *ranges = malloc(max_ranges * sizeof(struct gpa_range));
    size_t n_ranges = 0;

    for (int t = 0; t < 4 && budget > 0 && ranges != NULL; t++) {
        uint32_t take = t_cnt[t] < budget ? t_cnt[t] : budget;
        for (uint32_t i = 0; i < take; i++) {
            uint64_t gpa = (uint64_t)g_tier_pfns[t][i] << 12;
            if (n_ranges > 0 && ranges[n_ranges - 1].gpa + ranges[n_ranges - 1].len == gpa) {
                ranges[n_ranges - 1].len += PAGE_SIZE;
            } else {
                if (n_ranges == max_ranges) {
                    max_ranges *= 2;
                    struct gpa_range *nr = realloc(ranges, max_ranges * sizeof(struct gpa_range));
                    if (!nr) break;
                    ranges = nr;
                }
                ranges[n_ranges].gpa = gpa;
                ranges[n_ranges].len = PAGE_SIZE;
                n_ranges++;
            }
        }
        used_t[t] = take;
        out_pages += take;
        budget -= take;
    }

    uint64_t scan_us = (mono_ns() - t0) / 1000ULL;
    char hdr[256];
    int hlen = snprintf(hdr, sizeof(hdr), "HINTS %zu %u %u %u %u %u %llu\n",
                        n_ranges, out_pages, used_t[0], used_t[1], used_t[2] + used_t[3], t4_prot,
                        (unsigned long long)scan_us);
    if (send_all(fd, hdr, (size_t)hlen) == 0 && n_ranges > 0 && ranges != NULL) {
        (void)send_all(fd, ranges, n_ranges * sizeof(struct gpa_range));
    }
    free(ranges);
}

static int make_unix_server(const char *path) {
    unlink(path);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0 || listen(fd, 16) < 0) {
        close(fd);
        return -1;
    }
    chmod(path, 0666);
    return fd;
}

static int make_tcp_server(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((uint16_t)port);
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0 || listen(fd, 4) < 0) {
        close(fd);
        return -1;
    }
    return fd;
}

int main(int argc, char **argv) {
    const char *sock_path = (argc > 1) ? argv[1] : "/mnt/workload/tmp/controller.sock";
    int tcp_port = (argc > 2) ? atoi(argv[2]) : 9753;
    int enable_short_tick = (argc > 3) ? atoi(argv[3]) : 0;

    if (parse_iomem() < 0) {
        fprintf(stderr, "Failed to parse /proc/iomem\n");
        return 1;
    }
    g_kflags_fd = open("/proc/kpageflags", O_RDONLY);
    g_kcg_fd = open("/proc/kpagecgroup", O_RDONLY);
    if (g_kflags_fd < 0 || g_kcg_fd < 0) {
        perror("open kpageflags/kpagecgroup");
        return 1;
    }
    g_meta = calloc(g_max_pfn + 1, sizeof(struct pfn_meta));
    g_kflags_buf = malloc(CHUNK_PFNS * sizeof(uint64_t));
    g_kcg_buf = malloc(CHUNK_PFNS * sizeof(uint64_t));
    g_tier_cap = 262144U; /* 1 GiB max pages per tier = 1 MiB each */
    for (int t = 0; t < 4; t++) {
        g_tier_pfns[t] = malloc(g_tier_cap * sizeof(uint32_t));
    }
    if (!g_meta || !g_kflags_buf || !g_kcg_buf || !g_tier_pfns[0] || !g_tier_pfns[1] || !g_tier_pfns[2] || !g_tier_pfns[3]) {
        fprintf(stderr, "OOM allocating scanner tables\n");
        return 1;
    }
    /* Mark agent's own pages KPF_MLOCKED inside Guest so SCAN never self-evicts its tables */
    if (mlockall(MCL_CURRENT) != 0) {
        perror("mlockall warning");
    }

    int unix_fd = make_unix_server(sock_path);
    int tcp_fd = make_tcp_server(tcp_port);
    if (unix_fd < 0 || tcp_fd < 0) {
        perror("make server sockets");
        return 1;
    }

    /* Initial baseline scan: boot OS pages marked allocated with birth_call=0 */
    update_kpage_history(0, 0);
    fprintf(stderr, "pt_v32_guest_agent ready: max_pfn=%llu, sock=%s, port=%d, short_tick=%d\n",
            (unsigned long long)g_max_pfn, sock_path, tcp_port, enable_short_tick);
    fflush(stderr);

    char tcp_buf[1024];
    size_t tcp_len = 0;
    uint64_t last_active_sample_ns = 0;
    uint64_t last_500ms_tick_ns = mono_ns();

    for (;;) {
        struct pollfd pfds[3];
        int nfds = 2;
        pfds[0].fd = unix_fd;
        pfds[0].events = POLLIN;
        pfds[1].fd = tcp_fd;
        pfds[1].events = POLLIN;
        if (g_host_fd >= 0) {
            pfds[2].fd = g_host_fd;
            pfds[2].events = POLLIN;
            nfds = 3;
        }
        int pr = poll(pfds, (nfds_t)nfds, 50);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }

        /* 1. Accept tool start/end boundary event from replay_agentcgroup.py */
        if (pfds[0].revents & POLLIN) {
            int cfd = accept(unix_fd, NULL, NULL);
            if (cfd >= 0) {
                char req[4096];
                ssize_t n = read(cfd, req, sizeof(req) - 1);
                const char *ack = "{\"preferred_node\":0}\n";
                ssize_t _w = write(cfd, ack, strlen(ack));
                (void)_w;
                close(cfd);
                if (n > 0) {
                    req[n] = '\0';
                    if (strstr(req, "\"event\": \"start\"") || strstr(req, "\"event\":\"start\"")) {
                        g_call_id++;
                        g_in_active = 1;
                        notify_host_event("START", g_call_id);
                        /* Trigger first active PID sample quickly (50ms after start) */
                        last_active_sample_ns = mono_ns() - 100000000ULL;
                    } else if (strstr(req, "\"event\": \"end\"") || strstr(req, "\"event\":\"end\"")) {
                        sample_workload_pids(g_call_id);
                        update_kpage_history(g_call_id, 1);
                        g_in_active = 0;
                        notify_host_event("END", g_call_id);
                    }
                }
            }
        }

        /* 2. Accept Host TCP control connection */
        if (pfds[1].revents & POLLIN) {
            int hfd = accept(tcp_fd, NULL, NULL);
            if (hfd >= 0) {
                int one = 1;
                setsockopt(hfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                if (g_host_fd >= 0) close(g_host_fd);
                g_host_fd = hfd;
                tcp_len = 0;
            }
        }

        /* 3. Handle Host TCP commands (SCAN <mode> <max_pages> / PING) */
        if (nfds == 3 && (pfds[2].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t n = read(g_host_fd, tcp_buf + tcp_len, sizeof(tcp_buf) - 1 - tcp_len);
            if (n <= 0) {
                close(g_host_fd);
                g_host_fd = -1;
                tcp_len = 0;
            } else {
                tcp_len += (size_t)n;
                tcp_buf[tcp_len] = '\0';
                char *nl;
                while ((nl = strchr(tcp_buf, '\n')) != NULL) {
                    *nl = '\0';
                    char cmd[32], mode[32];
                    unsigned int maxp = 0;
                    if (sscanf(tcp_buf, "%31s %31s %u", cmd, mode, &maxp) == 3 && strcmp(cmd, "SCAN") == 0) {
                        handle_scan_cmd(g_host_fd, mode, maxp);
                    } else if (strncmp(tcp_buf, "PING", 4) == 0) {
                        (void)send_all(g_host_fd, "PONG\n", 5);
                    }
                    size_t rem = tcp_len - (size_t)((nl + 1) - tcp_buf);
                    memmove(tcp_buf, nl + 1, rem);
                    tcp_len = rem;
                    tcp_buf[tcp_len] = '\0';
                }
            }
        }

        /* 4. Periodic active workload PID pagemap sampling (every 150ms while tool runs) */
        uint64_t now = mono_ns();
        if (g_in_active && now - last_active_sample_ns >= 150000000ULL) {
            sample_workload_pids(g_call_id);
            last_active_sample_ns = now;
        }
        /* 5. Pure 500ms tick only when short500 baseline mode is active */
        if (enable_short_tick && now - last_500ms_tick_ns >= 500000000ULL) {
            sample_workload_pids(0);
            update_kpage_history(0, 0);
            last_500ms_tick_ns = now;
        }
    }
    return 0;
}
