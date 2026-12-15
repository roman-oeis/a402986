#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <omp.h>

constexpr int MAX_N = 32;

struct State {
    int n;
    int8_t seq[MAX_N];
    int8_t vis[MAX_N];
    int8_t m_dy[MAX_N];
    int8_t m_dx[MAX_N];
};

static inline int ceil_div(int num, int den) {
    return (num >= 0) ? (num + den - 1) / den : (num / den);
}

// Sound upper bound on visible elements in known right suffix {max(idx+1, n-1-idx) .. n-1}
// given k's running max slope (cur_dy / cur_dx) up to idx. Exact when mid_rem == 0.
// Requires st.seq[0 .. idx] to be populated.
static inline int max_suffix_vis(const int8_t* seq, int n, int idx, int k, int cur_dy, int cur_dx) {
    int j_start = (n - 1 - idx == idx) ? (idx - 1) : idx;
    int cnt = 0;
    for (int j = j_start; j >= 0; j--) {
        int p = n - 1 - j;
        int dy = (int)seq[j] - (int)seq[k];
        int dx = p - k;
        if (dy * cur_dx >= cur_dy * dx) {
            cur_dy = dy;
            cur_dx = dx;
            cnt++;
        }
    }
    return cnt;
}

uint64_t backtrack(State& st, int idx, int stop_idx = -1, std::vector<State>* tasks = nullptr) {
    if (tasks != nullptr && idx == stop_idx) {
        tasks->push_back(st);
        return 0;
    }

    int n = st.n;
    int mid = (n + 1) / 2;
    int rem = n - 1 - idx;
    int mid_rem = std::max(0, n - 2 - 2 * idx);
    bool at_last_half = (idx == mid - 1);  // mid_rem == 0

    int lo = 2;
    int hi = n - 1;
    int active_prefix = 0;
    int base_rem_cross = 0;
    int8_t thresh_arr[MAX_N];

    for (int k = 0; k <= idx - 2; k++) {
        int need = st.seq[k] - st.vis[k];
        if (need < 0 || need > rem + 1) return 0;

        int dx = idx - k;
        int thresh = st.seq[k] + ceil_div((int)st.m_dy[k] * dx, (int)st.m_dx[k]);
        thresh_arr[k] = (int8_t)std::clamp(thresh, 0, n);

        if (need == 0) {
            if (thresh - 1 < hi) hi = thresh - 1;
        } else {
            active_prefix++;
            int cap = rem + 1;
            if (st.m_dy[k] > 0) {
                int j_max = k + ((n - 1 - st.seq[k]) * st.m_dx[k]) / st.m_dy[k];
                cap = (j_max < idx) ? 0 : std::min(rem + 1, j_max - idx + 1);
            }
            if (need > cap) return 0;
            if (need == cap && thresh > lo) lo = thresh;

            int need_after = need - 1;
            if (need_after > 0) {
                int max_val = st.seq[k] + ((n - 1 - st.seq[k]) * dx) / (dx + need_after);
                int bound = std::max(thresh - 1, max_val);
                if (bound < hi) hi = bound;
            }
        }
        if (lo > hi) return 0;
        base_rem_cross += need;
    }

    int k0 = idx - 1;
    int need0_after = st.seq[k0] - (st.vis[k0] + 1);
    if (need0_after < 0 || need0_after > rem) return 0;
    if (need0_after == 0) {
        if (st.seq[k0] + 1 > lo) {
            lo = st.seq[k0] + 1;
            if (lo > hi) return 0;
        }
    } else {
        active_prefix++;
        int max_val0 = st.seq[k0] + (n - 1 - st.seq[k0]) / (1 + need0_after);
        if (max_val0 < hi) hi = max_val0;
        if (lo > hi) return 0;
    }

    if (active_prefix + rem < st.seq[0]) return 0;

    for (int pass = 0; pass < 2; pass++) {
        int min_v = 1, max_v = 1;
        for (int k = 0; k <= idx - 2; k++) {
            if (thresh_arr[k] <= lo) min_v++;
            if (thresh_arr[k] <= hi) max_v++;
        }
        if (min_v + 1 > lo) lo = min_v + 1;
        if (max_v + rem < hi) hi = max_v + rem;
        if (lo > hi) return 0;
    }

    int min_rem_cross = std::max(0, 2 * (rem - 1) + (int)st.seq[0] - rem * (rem - 1));
    int max_rem_cross = rem * (n - 1) - 2 * (rem >= 2 ? rem - 1 : 0);

    uint32_t vis_mask = 0;
    uint32_t bucket[MAX_N] = {0};
    for (int k = 0; k <= idx - 2; k++) {
        int t = thresh_arr[k];
        if (t <= lo) vis_mask |= (1u << k);
        else if (t <= hi) bucket[t] |= (1u << k);
    }

    int init_pop = __builtin_popcount(vis_mask);
    int v_cnt = 1 + init_pop;
    int rem_cross = base_rem_cross + need0_after - init_pop;

    bool is_odd_center = ((n & 1) != 0) && at_last_half;

    uint64_t count = 0;
    int8_t old_dy[MAX_N], old_dx[MAX_N];

    for (int val = lo; val <= hi; val++) {
        if (val > lo) {
            uint32_t newly = bucket[val];
            vis_mask |= newly;
            int add = __builtin_popcount(newly);
            v_cnt += add;
            rem_cross -= add;
        }

        if (v_cnt + 1 > hi) break;
        if (is_odd_center && val != 2 * v_cnt) continue;

        int self_need = val - v_cnt;
        if (self_need < 1 || self_need > rem) continue;

        int cur_rem_cross = rem_cross + self_need;
        if (cur_rem_cross < min_rem_cross || cur_rem_cross > max_rem_cross) continue;

        if (active_prefix + rem == st.seq[0]) {
            if (need0_after > 0 && val > st.seq[k0]) {
                if (k0 + (n - 1 - st.seq[k0]) / (val - st.seq[k0]) < n - 1) continue;
            }
            bool reach_ok = true;
            for (int k = 0; k <= idx - 2; k++) {
                int was_vis = (vis_mask >> k) & 1;
                if ((st.seq[k] - st.vis[k]) - was_vis > 0) {
                    int s_dy = was_vis ? (val - st.seq[k]) : st.m_dy[k];
                    int s_dx = was_vis ? (idx - k) : st.m_dx[k];
                    if (s_dy > 0 && k + ((n - 1 - st.seq[k]) * s_dx) / s_dy < n - 1) {
                        reach_ok = false;
                        break;
                    }
                }
            }
            if (!reach_ok) continue;
        }

        st.seq[idx] = (int8_t)val;

        if (at_last_half) {
            if (need0_after != max_suffix_vis(st.seq, n, idx, k0, val - st.seq[k0], 1)) continue;
            if (self_need != max_suffix_vis(st.seq, n, idx, idx, -1000, 1)) continue;

            bool exact_ok = true;
            for (int k = 0; k <= idx - 2; k++) {
                int was_vis = (vis_mask >> k) & 1;
                int need_after = (st.seq[k] - st.vis[k]) - was_vis;
                int s_dy = was_vis ? (val - st.seq[k]) : st.m_dy[k];
                int s_dx = was_vis ? (idx - k) : st.m_dx[k];
                if (need_after != max_suffix_vis(st.seq, n, idx, k, s_dy, s_dx)) {
                    exact_ok = false;
                    break;
                }
            }
            if (exact_ok) count++;
            continue;
        }

        if (need0_after == 0 || need0_after > mid_rem) {
            int max_r0 = max_suffix_vis(st.seq, n, idx, k0, val - st.seq[k0], 1);
            if (need0_after > mid_rem + max_r0) continue;
        }

        bool sym_ok = true;
        for (int k = 0; k <= idx - 2; k++) {
            int was_vis = (vis_mask >> k) & 1;
            int need_after = (st.seq[k] - st.vis[k]) - was_vis;
            if (need_after == 0 || need_after > mid_rem) {
                int s_dy = was_vis ? (val - st.seq[k]) : st.m_dy[k];
                int s_dx = was_vis ? (idx - k) : st.m_dx[k];
                int max_rk = max_suffix_vis(st.seq, n, idx, k, s_dy, s_dx);
                if (need_after > mid_rem + max_rk) {
                    sym_ok = false;
                    break;
                }
            }
        }
        if (!sym_ok) continue;

        if (self_need > mid_rem) {
            int max_r_self = max_suffix_vis(st.seq, n, idx, idx, -1000, 1);
            if (self_need > mid_rem + max_r_self) continue;
        }

        st.vis[idx] = (int8_t)v_cnt;
        st.vis[k0]++;
        st.m_dy[k0] = (int8_t)(val - st.seq[k0]);
        st.m_dx[k0] = 1;

        uint32_t m = vis_mask;
        while (m) {
            int k = __builtin_ctz(m);
            m &= m - 1;
            old_dy[k] = st.m_dy[k];
            old_dx[k] = st.m_dx[k];
            st.vis[k]++;
            st.m_dy[k] = (int8_t)(val - st.seq[k]);
            st.m_dx[k] = (int8_t)(idx - k);
        }

        count += backtrack(st, idx + 1, stop_idx, tasks);

        st.vis[k0]--;
        m = vis_mask;
        while (m) {
            int k = __builtin_ctz(m);
            m &= m - 1;
            st.vis[k]--;
            st.m_dy[k] = old_dy[k];
            st.m_dx[k] = old_dx[k];
        }
    }
    return count;
}

uint64_t solve(int target_n) {
    if (target_n <= 2) return 1;

    int mid = (target_n + 1) / 2;
    int init_len = std::min(5, mid - 1);
    std::vector<State> tasks;

    for (int v0 = 1; v0 <= target_n - 1; v0++) {
        State st{};
        st.n = target_n;
        st.seq[0] = (int8_t)v0;
        if (init_len <= 1) {
            tasks.push_back(st);
        } else {
            backtrack(st, 1, init_len, &tasks);
        }
    }

    uint64_t total = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:total)
    for (int t = 0; t < (int)tasks.size(); t++) {
        State st = tasks[t];
        total += backtrack(st, init_len);
    }
    return total;
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::fprintf(stderr, "Usage: %s <n> | <start_n> <end_n>\n", argv[0]);
        return 1;
    }
    int start_n = std::atoi(argv[1]);
    int end_n = (argc == 3) ? std::atoi(argv[2]) : start_n;
    if (start_n < 1 || end_n >= MAX_N || start_n > end_n) {
        std::fprintf(stderr, "Error: require 1 <= start_n <= end_n < %d\n", MAX_N);
        return 1;
    }

    for (int target_n = start_n; target_n <= end_n; target_n++) {
        double t0 = omp_get_wtime();
        uint64_t ans = solve(target_n);
        double elapsed = omp_get_wtime() - t0;
        std::printf("n = %2d: %llu (%.3fs)\n", target_n, (unsigned long long)ans, elapsed);
        std::fflush(stdout);
    }
    return 0;
}
