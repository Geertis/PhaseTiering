/*
 * pt_v34_guest_agent.c — Unified Guest-side Agent for PhaseTiering v3.4.
 *
 * Replaces per-VM SSH + capacity_guest.py + TCP control channels with a single
 * static C daemon listening on AF_VSOCK (VMADDR_CID_ANY, port 9753) (plus optional
 * TCP listener when tcp_port > 0 for transport microbenchmarks).
 *
 * Multiplexed RPC + Push protocol over ONE persistent virtio-vsock stream:
 *   Guest -> Host push:
 *     - EV READY <call_id> <mono_ns> (gated re-entry, ACK held until GRANT)
 *     - EV START <call_id> <mono_ns>\n
 *     - EV END <call_id> <mono_ns>\n
 *     - DONE <rc> <wall_ms> <guest_oom_kill> <cg_oom_kill>\n
 *   Host -> Guest RPC (serialized in-order over the same stream):
 *     - GATE before RUN -> EV GATED 0 <mono_ns>, GRANT <call_id> -> EV START
 *     - PING                         -> PONG <mono_ns>\n
 *     - SCAN <mode> <max_pages>      -> HINTS <n_ranges> <pages> <t0> <t1> <t23> <t4> <us>\n + binary ranges
 *     - DIAG                         -> DIAG <mono_ns> <guest_oom> <cg_oom> <wl_mem_b> <wl_cpu_us> <wl_anon_b> <wl_file_b> <wl_pids>\n
 *     - RUN <script_path>            -> RUN_OK <pid>\n  (async child; pushes DONE ... on exit)
 *     - READFILE <path>              -> FILE <len>\n + <len raw bytes>  (or FILE -1\n on error)
 *     - POWEROFF                     -> BYE\n  (triggers sync + poweroff)
 */

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/vm_sockets.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define PAGE_SIZE       4096ULL
#define MAX_RAM_RANGES  32
#define CHUNK_PFNS      65536U

#define KPF_REFERENCED  (1ULL << 2)
#define KPF_LRU         (1ULL << 5)
#define KPF_ACTIVE      (1ULL << 6)
#define KPF_SLAB        (1ULL << 7)
#define KPF_BUDDY       (1ULL << 10)
#define KPF_UNEVICTABLE (1ULL << 18)
#define KPF_MLOCKED     (1ULL << 19)
#define KPF_NOPAGE      (1ULL << 20)

#define F_WAS_BUDDY      (1U << 0)
#define F_WAS_ACTIVE     (1U << 1)
#define F_PROMOTED_XCALL (1U << 2)

struct ram_range {
    uint64_t pfn_lo;
    uint64_t pfn_hi;
};

struct pfn_meta {
    uint16_t birth_call;
    uint16_t last_mapped_call;
    uint8_t  mapped_calls;
    uint8_t  flags;
    uint16_t last_500ms;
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

static pid_t g_run_pid = -1;
static uint64_t g_run_start_ns = 0;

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
            if (p_lo < 256) p_lo = 256;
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

static void sample_workload_pids(uint16_t cid) {
    FILE *pf = fopen("/sys/fs/cgroup/agent-workload/cgroup.procs", "r");
    if (!pf) return;
    uint16_t now100 = mono_100ms();
    int pid = 0;
    uint64_t *pm_buf = g_kflags_buf;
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
                    if (is_act) m->flags |= F_WAS_ACTIVE;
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

static uint64_t read_kv_u64(const char *path, const char *key) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char k[64];
    unsigned long long v = 0;
    uint64_t out = 0;
    while (fscanf(f, "%63s %llu", k, &v) == 2) {
        if (strcmp(k, key) == 0) {
            out = (uint64_t)v;
            break;
        }
    }
    fclose(f);
    return out;
}

static uint64_t read_single_u64(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    unsigned long long v = 0;
    if (fscanf(f, "%llu", &v) != 1) v = 0;
    fclose(f);
    return (uint64_t)v;
}

static uint32_t count_lines(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    uint32_t c = 0;
    int ch;
    while ((ch = fgetc(f)) != EOF) {
        if (ch == '\n') c++;
    }
    fclose(f);
    return c;
}

static void handle_diag_cmd(int fd) {
    uint64_t now = mono_ns();
    uint64_t guest_oom = read_kv_u64("/proc/vmstat", "oom_kill");
    uint64_t cg_oom = read_kv_u64("/sys/fs/cgroup/agent-workload/memory.events", "oom_kill");
    uint64_t wl_mem = read_single_u64("/sys/fs/cgroup/agent-workload/memory.current");
    uint64_t wl_cpu = read_kv_u64("/sys/fs/cgroup/agent-workload/cpu.stat", "usage_usec");
    uint64_t wl_anon = read_kv_u64("/sys/fs/cgroup/agent-workload/memory.stat", "anon");
    uint64_t wl_file = read_kv_u64("/sys/fs/cgroup/agent-workload/memory.stat", "file");
    uint32_t wl_pids = count_lines("/sys/fs/cgroup/agent-workload/cgroup.procs");
    char out[256];
    int n = snprintf(out, sizeof(out), "DIAG %llu %llu %llu %llu %llu %llu %llu %u\n",
                     (unsigned long long)now,
                     (unsigned long long)guest_oom,
                     (unsigned long long)cg_oom,
                     (unsigned long long)wl_mem,
                     (unsigned long long)wl_cpu,
                     (unsigned long long)wl_anon,
                     (unsigned long long)wl_file,
                     (unsigned)wl_pids);
    (void)send_all(fd, out, (size_t)n);
}

static void handle_run_cmd(int fd, const char *script_path) {
    if (g_run_pid > 0) {
        (void)send_all(fd, "RUN_ERR BUSY\n", 13);
        return;
    }
    pid_t pid = fork();
    if (pid < 0) {
        (void)send_all(fd, "RUN_ERR FORK\n", 13);
        return;
    }
    if (pid == 0) {
        setsid();
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) { dup2(devnull, 0); close(devnull); }
        int logfd = open("/tmp/replay_v34.log", O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (logfd >= 0) {
            dup2(logfd, 1);
            dup2(logfd, 2);
            close(logfd);
        }
        execl("/bin/bash", "bash", script_path, (char *)NULL);
        _exit(127);
    }
    g_run_pid = pid;
    g_run_start_ns = mono_ns();
    char out[64];
    int n = snprintf(out, sizeof(out), "RUN_OK %d\n", (int)pid);
    (void)send_all(fd, out, (size_t)n);
}

static void check_run_child(void) {
    if (g_run_pid <= 0) return;
    int status = 0;
    pid_t r = waitpid(g_run_pid, &status, WNOHANG);
    if (r == g_run_pid) {
        int rc = WIFEXITED(status) ? WEXITSTATUS(status) : (WIFSIGNALED(status) ? -WTERMSIG(status) : -1);
        uint64_t wall_ms = (mono_ns() - g_run_start_ns) / 1000000ULL;
        uint64_t guest_oom = read_kv_u64("/proc/vmstat", "oom_kill");
        uint64_t cg_oom = read_kv_u64("/sys/fs/cgroup/agent-workload/memory.events", "oom_kill");
        g_run_pid = -1;
        if (g_host_fd >= 0) {
            char msg[160];
            int n = snprintf(msg, sizeof(msg), "DONE %d %llu %llu %llu\n",
                             rc, (unsigned long long)wall_ms,
                             (unsigned long long)guest_oom,
                             (unsigned long long)cg_oom);
            if (send_all(g_host_fd, msg, (size_t)n) < 0) {
                close(g_host_fd);
                g_host_fd = -1;
            }
        }
    }
}

static void handle_readfile_cmd(int fd, const char *path) {
    int rfd = open(path, O_RDONLY);
    if (rfd < 0) {
        (void)send_all(fd, "FILE -1\n", 8);
        return;
    }
    size_t cap = 65536;
    size_t got = 0;
    char *buf = malloc(cap);
    if (!buf) {
        close(rfd);
        (void)send_all(fd, "FILE -1\n", 8);
        return;
    }
    for (;;) {
        if (got == cap) {
            if (cap >= 32 * 1024 * 1024) break;
            cap *= 2;
            char *nb = realloc(buf, cap);
            if (!nb) { free(buf); close(rfd); (void)send_all(fd, "FILE -1\n", 8); return; }
            buf = nb;
        }
        ssize_t n = read(rfd, buf + got, cap - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            free(buf);
            close(rfd);
            (void)send_all(fd, "FILE -1\n", 8);
            return;
        }
        if (n == 0) break;
        got += (size_t)n;
    }
    close(rfd);
    char hdr[64];
    int hlen = snprintf(hdr, sizeof(hdr), "FILE %zu\n", got);
    if (send_all(fd, hdr, (size_t)hlen) == 0 && got > 0) {
        (void)send_all(fd, buf, got);
    }
    free(buf);
}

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
                    if (age100 >= 5) tier = 0;
                    else { t4_prot++; tier = -1; }
                } else if (is_chrono) {
                    if (is_lru && !is_act && !is_ref) tier = 0;
                    else if (is_lru && !is_act) tier = 1;
                    else if (!is_act) tier = 2;
                    else { t4_prot++; tier = -1; }
                }

                if (tier >= 0 && tier < 4 && t_cnt[tier] < g_tier_cap) {
                    g_tier_pfns[tier][t_cnt[tier]++] = (uint32_t)pfn;
                }
            }
            cur += n;
        }
    }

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

static int make_vsock_server(unsigned int port) {
    int fd = socket(AF_VSOCK, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_vm addr;
    memset(&addr, 0, sizeof(addr));
    addr.svm_family = AF_VSOCK;
    addr.svm_cid = VMADDR_CID_ANY;
    addr.svm_port = port;
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0 || listen(fd, 8) < 0) {
        close(fd);
        return -1;
    }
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
    unsigned int vsock_port = (argc > 2) ? (unsigned int)atoi(argv[2]) : 9753U;
    int tcp_port = (argc > 3) ? atoi(argv[3]) : 0; /* 0 = pure virtio-vsock, no TCP listener */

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
    g_tier_cap = 262144U;
    for (int t = 0; t < 4; t++) {
        g_tier_pfns[t] = malloc(g_tier_cap * sizeof(uint32_t));
    }
    if (!g_meta || !g_kflags_buf || !g_kcg_buf || !g_tier_pfns[0] || !g_tier_pfns[1] || !g_tier_pfns[2] || !g_tier_pfns[3]) {
        fprintf(stderr, "OOM allocating scanner tables\n");
        return 1;
    }
    if (mlockall(MCL_CURRENT) != 0) {
        perror("mlockall warning");
    }

    int unix_fd = make_unix_server(sock_path);
    int vsock_fd = make_vsock_server(vsock_port);
    int tcp_fd = (tcp_port > 0) ? make_tcp_server(tcp_port) : -1;
    if (unix_fd < 0 || (vsock_fd < 0 && tcp_fd < 0)) {
        perror("make server sockets (unix/vsock/tcp)");
        return 1;
    }

    update_kpage_history(0, 0);
    fprintf(stderr, "pt_v34_guest_agent ready: max_pfn=%llu, sock=%s, vsock_port=%u (fd=%d), tcp_port=%d (fd=%d)\n",
            (unsigned long long)g_max_pfn, sock_path, vsock_port, vsock_fd, tcp_port, tcp_fd);
    fflush(stderr);

    char cmd_buf[2048];
    size_t cmd_len = 0;
    uint64_t last_active_sample_ns = 0;
    int gated = 0, pending = -1;
    const char *ack = "{\"preferred_node\":0}\n";

    for (;;) {
        check_run_child();

        struct pollfd pfds[5];
        int idx_unix = -1, idx_vsock = -1, idx_tcp = -1, idx_host = -1;
        int nfds = 0;
        idx_unix = nfds; pfds[nfds].fd = unix_fd; pfds[nfds].events = POLLIN; nfds++;
        if (vsock_fd >= 0) {
            idx_vsock = nfds; pfds[nfds].fd = vsock_fd; pfds[nfds].events = POLLIN; nfds++;
        }
        if (tcp_fd >= 0) {
            idx_tcp = nfds; pfds[nfds].fd = tcp_fd; pfds[nfds].events = POLLIN; nfds++;
        }
        if (g_host_fd >= 0) {
            idx_host = nfds; pfds[nfds].fd = g_host_fd; pfds[nfds].events = POLLIN; nfds++;
        }

        int idx_pending = -1;
        if (pending >= 0) {
            idx_pending = nfds;
            pfds[nfds].fd = pending; pfds[nfds].events = POLLRDHUP; nfds++;
        }
        int pr = poll(pfds, (nfds_t)nfds, 50);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }

        // Never block the vsock control channel while a tool waits for a permit.
        if (pending >= 0 && (g_host_fd < 0 || pfds[idx_pending].revents)) {
            // A legacy client may time out and proceed without its ACK.
            (void)send_all(pending, ack, strlen(ack));
            close(pending);
            pending = -1;
            gated = 0;
            g_in_active = 1;
            notify_host_event("BYPASS", g_call_id);
            notify_host_event("START", g_call_id);
        }
        if (idx_unix >= 0 && (pfds[idx_unix].revents & POLLIN)) {
            int cfd = accept(unix_fd, NULL, NULL);
            if (cfd >= 0) {
                char req[4096];
                ssize_t n = read(cfd, req, sizeof(req) - 1);
                req[n > 0 ? n : 0] = 0;
                int start = strstr(req, "\"event\": \"start\"") || strstr(req, "\"event\":\"start\"");
                if (start) g_call_id++;
                if (start && gated && g_call_id > 1 && g_host_fd >= 0 && pending < 0) {
                    pending = cfd;
                    notify_host_event("READY", g_call_id);
                } else {
                    (void)send_all(cfd, ack, strlen(ack));
                    close(cfd);
                    if (start) {
                        g_in_active = 1;
                        notify_host_event("START", g_call_id);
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

        if (idx_vsock >= 0 && (pfds[idx_vsock].revents & POLLIN)) {
            int hfd = accept(vsock_fd, NULL, NULL);
            if (hfd >= 0) {
                if (g_host_fd >= 0) close(g_host_fd);
                g_host_fd = hfd;
                cmd_len = 0;
            }
        }

        if (idx_tcp >= 0 && (pfds[idx_tcp].revents & POLLIN)) {
            int hfd = accept(tcp_fd, NULL, NULL);
            if (hfd >= 0) {
                int one = 1;
                setsockopt(hfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                if (g_host_fd >= 0) close(g_host_fd);
                g_host_fd = hfd;
                cmd_len = 0;
            }
        }

        if (idx_host >= 0 && (pfds[idx_host].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t n = read(g_host_fd, cmd_buf + cmd_len, sizeof(cmd_buf) - 1 - cmd_len);
            if (n <= 0) {
                close(g_host_fd);
                g_host_fd = -1;
                cmd_len = 0;
            } else {
                cmd_len += (size_t)n;
                cmd_buf[cmd_len] = '\0';
                char *nl;
                while ((nl = strchr(cmd_buf, '\n')) != NULL) {
                    *nl = '\0';
                    char cmd[32], arg1[512];
                    unsigned int maxp = 0;
                    if (sscanf(cmd_buf, "%31s %511s %u", cmd, arg1, &maxp) == 3 && strcmp(cmd, "SCAN") == 0) {
                        handle_scan_cmd(g_host_fd, arg1, maxp);
                    } else if (strcmp(cmd_buf, "GATE") == 0) {
                        gated = 1;
                        notify_host_event("GATED", 0);
                    } else if (sscanf(cmd_buf, "GRANT %u", &maxp) == 1 && pending >= 0 && maxp == g_call_id) {
                        if (send_all(pending, ack, strlen(ack)) < 0) {
                            gated = 0;
                            notify_host_event("BYPASS", g_call_id);
                        }
                        close(pending);
                        pending = -1;
                        g_in_active = 1;
                        notify_host_event("START", g_call_id);
                        last_active_sample_ns = mono_ns() - 100000000ULL;
                    } else if (strncmp(cmd_buf, "PING", 4) == 0) {
                        char pong[64];
                        int pn = snprintf(pong, sizeof(pong), "PONG %llu\n", (unsigned long long)mono_ns());
                        (void)send_all(g_host_fd, pong, (size_t)pn);
                    } else if (strncmp(cmd_buf, "DIAG", 4) == 0) {
                        handle_diag_cmd(g_host_fd);
                    } else if (sscanf(cmd_buf, "%31s %511s", cmd, arg1) == 2 && strcmp(cmd, "RUN") == 0) {
                        handle_run_cmd(g_host_fd, arg1);
                    } else if (sscanf(cmd_buf, "%31s %511s", cmd, arg1) == 2 && strcmp(cmd, "READFILE") == 0) {
                        handle_readfile_cmd(g_host_fd, arg1);
                    } else if (strncmp(cmd_buf, "POWEROFF", 8) == 0) {
                        (void)send_all(g_host_fd, "BYE\n", 4);
                        sync();
                        pid_t p = fork();
                        if (p == 0) {
                            execl("/sbin/poweroff", "poweroff", (char *)NULL);
                            execl("/usr/sbin/poweroff", "poweroff", (char *)NULL);
                            _exit(0);
                        }
                    }
                    size_t rem = cmd_len - (size_t)((nl + 1) - cmd_buf);
                    memmove(cmd_buf, nl + 1, rem);
                    cmd_len = rem;
                    cmd_buf[cmd_len] = '\0';
                }
            }
        }

        uint64_t now = mono_ns();
        if (g_in_active && now - last_active_sample_ns >= 150000000ULL) {
            sample_workload_pids(g_call_id);
            last_active_sample_ns = now;
        }
    }
    return 0;
}
