"""Vibration trend classification and onset estimation (make.fun bounty).

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the .out
file of the same stem in MAKEFUN_OUTPUT_DIR.

Pipeline: split floor (inactive) readings from active ones, drop isolated
glitches and brief restart transients, smooth the log level with a running
median, apply the insufficient-data rules, then look for the first sustained
departure above every level the history has already visited, estimate its
onset with a hinge fit, and tell a rise, a step and a spike apart from how
the level behaves after it.
"""
import json
import math
import os
from bisect import bisect_left, bisect_right

LABELS_CHANGE = ("sustained_rise", "step_stable", "spike_recovery")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    p = q * (len(s) - 1)
    i = int(p)
    j = min(i + 1, len(s) - 1)
    return s[i] + (s[j] - s[i]) * (p - i)


# ---------------------------------------------------------------- activity

def floor_threshold(logv):
    """Log threshold under which a reading is a floor (inactive) reading, or None."""
    s = sorted(logv)
    n = len(s)
    if n < 4:
        return None
    best_gap, best_i = 0.0, -1
    for i in range(n - 1):
        g = s[i + 1] - s[i]
        if g > best_gap:
            best_gap, best_i = g, i
    if best_i < 0:
        return None
    lo, hi = s[: best_i + 1], s[best_i + 1:]
    lo_med, hi_med = median(lo), median(hi)
    # floor readings sit far under the working level and at a small absolute value
    if best_gap < math.log(1.3) or hi_med - lo_med < math.log(3.0):
        return None
    if lo_med > math.log(0.25) or len(hi) < 2:
        return None
    return 0.5 * (s[best_i] + s[best_i + 1])


def split_activity(t, logv):
    """Return (active flags, low-glitch flags)."""
    n = len(t)
    thr = floor_threshold(logv)
    if thr is None:
        return [True] * n, [False] * n
    low = [v < thr for v in logv]
    active = [not x for x in low]
    glitch = [False] * n
    for i in range(n):
        if low[i]:
            prev_ok = i > 0 and not low[i - 1]
            next_ok = i < n - 1 and not low[i + 1]
            if prev_ok and next_ok:
                glitch[i] = True
    return active, glitch


# ---------------------------------------------------------------- cleaning

def remove_glitches(t, y):
    """Indices kept after dropping isolated outliers against their neighbours."""
    n = len(y)
    if n < 5:
        return list(range(n))
    keep = []
    for i in range(n):
        lo, hi = max(0, i - 3), min(n, i + 4)
        nb = [y[j] for j in range(lo, hi) if j != i]
        m = median(nb)
        dev = sorted(abs(v - m) for v in nb)
        mad = dev[len(dev) // 2] if dev else 0.0
        if abs(y[i] - m) > max(0.35, 6.0 * mad):
            # an outlier only counts as a glitch when it stands alone
            d = y[i] - m
            close = [j for j in range(lo, hi) if j != i and (y[j] - m) * d > 0.25 * d * d]
            if not close:
                continue
        keep.append(i)
    return keep


def restart_times(t_all, active):
    """Times at which activity resumes after a floor run or a long silent gap."""
    out = []
    n = len(t_all)
    i = 0
    last_active_t = None
    while i < n:
        if not active[i]:
            j = i
            while j < n and not active[j]:
                j += 1
            run_span = (t_all[j - 1] - t_all[i]) if j > i else 0.0
            if j < n and (j - i >= 2 or run_span > 0.5):
                out.append(t_all[j])
            i = j
            continue
        if last_active_t is not None and t_all[i] - last_active_t > 2.0:
            out.append(t_all[i])
        last_active_t = t_all[i]
        i += 1
    return out


def drop_transients(t, y, restarts, thr):
    """Indices kept after removing brief elevated readings right after restarts
    and other brief bumps that come back down within about two days."""
    n = len(t)
    drop = [False] * n
    for r in restarts:
        a = bisect_left(t, r)
        b = bisect_right(t, r + 2.5)
        c = bisect_right(t, r + 9.0)
        ref = [y[k] for k in range(b, c)]
        if len(ref) < 3:
            continue
        m = median(ref)
        for k in range(a, b):
            if y[k] > m + 0.5 * thr:
                drop[k] = True
    # brief bumps anywhere: rise above the recent level and return quickly
    i = 0
    while i < n:
        if drop[i]:
            i += 1
            continue
        prev = [y[k] for k in range(max(0, i - 8), i) if not drop[k] and t[k] > t[i] - 6.0]
        if len(prev) < 3:
            i += 1
            continue
        base = median(prev)
        if y[i] > base + thr:
            j = i
            while j < n and y[j] > base + 0.5 * thr:
                j += 1
            if j < n and t[j] - t[i] <= 2.5:
                for k in range(i, j):
                    drop[k] = True
                i = j
                continue
        i += 1
    return [k for k in range(n) if not drop[k]]


def smooth(t, y, half=1.0, kmin=5):
    """Running median over +-half days, widened to the kmin nearest readings."""
    n = len(t)
    out = [0.0] * n
    for i in range(n):
        a = bisect_left(t, t[i] - half)
        b = bisect_right(t, t[i] + half)
        if b - a < kmin:
            a2, b2 = a, b
            while b2 - a2 < kmin and (a2 > 0 or b2 < n):
                if a2 > 0 and (b2 >= n or t[i] - t[a2 - 1] <= t[b2] - t[i]):
                    a2 -= 1
                else:
                    b2 += 1
            a, b = a2, b2
        out[i] = median(y[a:b])
    return out


def downsample(t, y, cap=1500):
    n = len(t)
    if n <= cap:
        return t, y
    w = (t[-1] - t[0]) / cap or 1e-9
    bt, by = [], []
    i = 0
    while i < n:
        j = i
        edge = t[i] + w
        while j < n and t[j] < edge:
            j += 1
        bt.append(median(t[i:j]))
        by.append(median(y[i:j]))
        i = j
    return bt, by


# ---------------------------------------------------------------- analysis

def hinge_onset(t, y, lo_t, hi_t, powers=(0.5, 1.0, 2.0)):
    """Best fit of a flat level followed by c + s*(t - knot)**p over the given
    readings, the knot searched in [lo_t, hi_t]; returns the knot time."""
    n = len(t)
    cands = [v for v in t if lo_t <= v <= hi_t]
    if len(cands) > 150:
        step = len(cands) / 150.0
        cands = [cands[int(k * step)] for k in range(150)]
    sy = sum(y)
    best, best_tau = None, None
    for p in powers:
        for tau in cands:
            xs = [(v - tau) ** p if v > tau else 0.0 for v in t]
            sx = sum(xs)
            sxx = sum(x * x for x in xs)
            sxy = sum(x * v for x, v in zip(xs, y))
            den = n * sxx - sx * sx
            if den <= 1e-12:
                continue
            sl = (n * sxy - sx * sy) / den
            if sl <= 0:
                continue
            c = (sy - sl * sx) / n
            sse = sum((v - c - sl * x) ** 2 for x, v in zip(xs, y))
            if best is None or sse < best:
                best, best_tau = sse, tau
    return best_tau


def classify(ts, vs):
    n = len(ts)
    logv = [math.log(max(v, 1e-12)) for v in vs]
    active, glitch = split_activity(ts, logv)

    # rule A and rule B use the active timestamps with glitches kept
    full_idx = [i for i in range(n) if active[i] or glitch[i]]
    if len(full_idx) < 15:
        return "insufficient_data", None
    first_t, last_t = ts[full_idx[0]], ts[full_idx[-1]]
    if last_t - first_t < 14.0:
        return "insufficient_data", None

    act_idx = [i for i in range(n) if active[i]]
    t = [ts[i] for i in act_idx]
    y = [logv[i] for i in act_idx]
    keep = remove_glitches(t, y)
    t = [t[k] for k in keep]
    y = [y[k] for k in keep]
    if len(t) < 8:
        return "insufficient_data", None

    restarts = restart_times(ts, active)
    # noise scale from the first days
    t0 = t[0]
    pre0 = [v for tv, v in zip(t, y) if tv < t0 + 10.0]
    if len(pre0) < 4:
        pre0 = y[: max(4, len(y) // 5)]
    s0 = smooth(t, y)
    resid = [abs(a - b) for a, b in zip(y, s0)]
    noise = 1.4826 * median(resid)
    thr = max(0.12, 3.0 * noise)

    keep = drop_transients(t, y, restarts, thr)
    t = [t[k] for k in keep]
    y = [y[k] for k in keep]
    t, y = downsample(t, y)
    if len(t) < 8:
        return "no_change", None
    S = smooth(t, y)
    m = len(t)

    found = detect(t, y, S, thr, full_ts=[ts[i] for i in full_idx])
    tail = tail_rule_c(ts, active, glitch, full_idx, t, y, S, thr)
    if found is None:
        if tail:
            return "insufficient_data", None
        return "no_change", None
    label, onset, post_ok = found
    if not post_ok:
        return "insufficient_data", None
    return label, onset


def departures(t, S, thr, start):
    """Sustained departures above the envelope of the history before them.

    Each is (index where the level first clears the envelope by thr, the
    envelope level, index where it came back down or None)."""
    m = len(t)
    out = []
    i = start
    while i < m:
        H = quantile(S[:i], 0.85)
        if S[i] > H + thr:
            j = i
            while j < m and S[j] > H + 0.5 * thr:
                j += 1
            if j >= m:
                out.append((i, H, None))
                break
            if t[j] - t[i] > 2.5:
                out.append((i, H, j))
            i = j
        else:
            i += 1
    return out


def detect(t, y, S, thr, full_ts):
    m = len(t)
    t0 = t[0]
    start = bisect_left(t, t0 + 10.0)
    if start >= m:
        return None
    deps = departures(t, S, thr, start)
    if not deps:
        return None
    final = [d for d in deps if d[2] is None]
    spike_ep = None
    if final:
        tc, ref, _ = final[0]
    else:
        # every departure came back: one genuine spike, or a recurring level
        lv = sorted((median(S[a:b]), a, h, b) for a, h, b in deps)
        if len(lv) > 1 and lv[-1][0] - lv[-2][0] < thr:
            return None
        spike_ep = lv[-1]
        tc, ref = spike_ep[1], spike_ep[2]
        # the same level coming back later is a recurring operating level
        lvl, a, h, b = spike_ep
        bar = h + 0.6 * (lvl - h)
        k = b
        while k < m:
            if S[k] > bar:
                j = k
                while j < m and S[j] > bar:
                    j += 1
                if t[j - 1] - t[k] > 2.0:
                    return None
                k = j
            else:
                k += 1
    B = median(S[:tc])
    # onset: walk back to the last reading still at the reference level
    back = tc
    while back > 0 and S[back] > ref + 0.3 * thr:
        back -= 1
    k = back
    while k + 1 < tc and y[k + 1] <= ref + 0.5 * thr:
        k += 1
    onset = t[k]
    U = ref

    # post-onset group, as the brief counts it (full active timestamps)
    post = [v for v in full_ts if v >= onset]
    pre = [v for v in full_ts if v < onset]
    pre_ok = len(pre) >= 6 and pre[-1] - pre[0] >= 10.0
    post_ok = len(post) >= 7 and post[-1] - post[0] >= 14.0
    if not pre_ok:
        return None

    post_i = [k for k in range(m) if t[k] >= onset]
    Sp = [S[k] for k in post_i]
    tp = [t[k] for k in post_i]
    P = max(Sp)
    # end level: last 10% of the post span, at least the last 5 readings
    span = tp[-1] - tp[0]
    e_from = tp[-1] - max(0.1 * span, 1.0)
    tail_vals = [y[k] for k in post_i if t[k] >= e_from]
    if len(tail_vals) < 5:
        tail_vals = [y[k] for k in post_i[-5:]]
    E = median(tail_vals)
    rise_total = P - U
    if spike_ep is not None or E - U < 0.5 * rise_total or E - B < thr:
        return "spike_recovery", onset, post_ok

    # rise or step: is the level still going up in the late part?
    late_from = tp[0] + 0.55 * span
    mid_from = tp[0] + 0.3 * span
    mid_vals = [S[k] for k in post_i if mid_from <= t[k] < late_from]
    late_vals = [S[k] for k in post_i if t[k] >= late_from]
    if not mid_vals or not late_vals:
        return "step_stable", onset, post_ok
    lt = [t[k] for k in post_i if t[k] >= late_from]
    ly = [y[k] for k in post_i if t[k] >= late_from]
    slope = lin_slope(lt, ly)
    late_gain = slope * (lt[-1] - lt[0]) if len(lt) > 1 else 0.0
    gain_from_mid = E - median(mid_vals)
    total = E - B
    if late_gain > max(0.5 * thr, 0.12 * total) and gain_from_mid > max(0.5 * thr, 0.1 * total):
        # a rise starts before it clears the envelope: fit where it bends up
        tk = hinge_onset(t, S, t[0] + 10.0, onset)
        if tk is not None and tk < onset:
            pre = [v for v in full_ts if v < tk]
            ka = bisect_left(t, tk)
            ko = bisect_left(t, onset)
            lvl_k = median(S[max(0, ka - 2): ka + 3])
            lvl_o = median(S[max(0, ko - 2): ko + 3])
            # only when the level really climbs between the knot and the walk-back point
            if len(pre) >= 6 and pre[-1] - pre[0] >= 10.0 and lvl_k - B < 0.8 * thr:
                onset = tk
        return "sustained_rise", onset, post_ok
    return "step_stable", onset, post_ok


def lin_slope(x, y):
    n = len(x)
    if n < 2:
        return 0.0
    mx = sum(x) / n
    my = sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx <= 0:
        return 0.0
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx


def tail_rule_c(ts, active, glitch, full_idx, t, y, S, thr):
    """Rule C: a clear upward departure only at the very end, 2 to 5 readings."""
    m = len(t)
    if m < 8:
        return False
    for k in range(2, 6):
        if k >= m - 4:
            break
        tail = y[m - k:]
        before = y[: m - k]
        hist_t = t[: m - k]
        recent = [v for tv, v in zip(hist_t, before) if tv >= hist_t[-1] - 10.0]
        if len(recent) < 4:
            recent = before[-6:]
        base = median(recent)
        U_all = quantile(S[: m - k], 0.95)
        if min(tail) > base + thr and min(tail) > U_all + 0.5 * thr:
            # the reading just before the tail must be at the old level
            if y[m - k - 1] > base + 0.5 * thr:
                continue
            first_tail_t = t[m - k]
            last_pre_t = t[m - k - 1]
            # full active timestamps for the time test
            full_t = [ts[i] for i in full_idx]
            last_active = full_t[-1]
            if last_active - 0.5 * (last_pre_t + first_tail_t) < 7.0:
                return True
    return False


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    for name in sorted(os.listdir(ind)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        label, onset = "no_change", None
        try:
            with open(os.path.join(ind, name), encoding="utf-8") as f:
                d = json.loads(f.readline())
            ts = [float(v) for v in d["timestamps"]]
            vs = [float(v) for v in d["values"]]
            label, onset = classify(ts, vs)
            if label in LABELS_CHANGE:
                if onset is None or not math.isfinite(onset):
                    onset = ts[len(ts) // 2]
                onset = min(max(onset, ts[0]), ts[-1])
                onset = round(onset, 4)
            else:
                onset = None
        except Exception:
            label, onset = "no_change", None
        os.makedirs(outd, exist_ok=True)
        with open(os.path.join(outd, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
