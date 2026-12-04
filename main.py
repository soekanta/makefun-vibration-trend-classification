"""Vibration Trend Classification and Onset Estimation.

Reads .in JSON files {"timestamps": [...], "values": [...]} from
MAKEFUN_INPUT_DIR (default /input) and writes {"label", "onset_time"}
JSON lines to matching .out files in MAKEFUN_OUTPUT_DIR (default /output).
Python 3.13 standard library only; deterministic; no network.
"""
import json
import math
import os

LABELS = {"sustained_rise", "step_stable", "spike_recovery", "no_change", "insufficient_data"}


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def quantile(xs, q):
    if not xs:
        return 0.0
    s = sorted(xs)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def mad_sigma(xs):
    if not xs:
        return 0.0
    med = median(xs)
    return 1.4826 * median([abs(x - med) for x in xs])


def detect_active(t, v):
    """Return readings above an inactive-floor cluster, if one is clear."""
    pairs = list(zip(t, v))
    if len(pairs) < 3:
        return pairs
    s = sorted(v)
    best = None
    for i in range(1, len(s)):
        if s[i - 1] <= 0:
            continue
        ratio = s[i] / s[i - 1]
        if ratio < 1.4:
            continue
        lower = s[:i]
        upper = s[i:]
        if len(lower) < 2 or not upper:
            continue
        lo_med = median(lower)
        up_med = median(upper)
        if up_med >= 3.0 * lo_med and s[i - 1] <= 0.5 * up_med:
            if best is None or ratio > best[0]:
                best = (ratio, math.sqrt(s[i - 1] * s[i]))
    if best is None:
        return pairs
    thr = best[1]
    active = [(tt, vv) for tt, vv in pairs if vv > thr]
    return active if active else pairs


def remove_glitches(active):
    """Remove isolated active outliers; multi-reading excursions stay."""
    if len(active) < 5:
        return list(active)
    out = []
    vals = [x[1] for x in active]
    for i, (tt, vv) in enumerate(active):
        neigh = vals[max(0, i - 3):i] + vals[i + 1:i + 4]
        if len(neigh) < 3:
            out.append((tt, vv))
            continue
        med = median(neigh)
        scale = max(mad_sigma(neigh), 0.05 * abs(med), 1e-9)
        ratio_bad = (med > 0 and (vv > 3.0 * med or vv < med / 3.0))
        if ratio_bad and abs(vv - med) > 6.0 * scale:
            continue
        out.append((tt, vv))
    return out if len(out) >= 3 else list(active)


def make_bins(clean):
    if not clean:
        return []
    t0 = clean[0][0]
    span = max(clean[-1][0] - t0, 0.0)
    width = max(0.5, span / 120.0) if span > 0 else 1.0
    bins = []
    start = 0
    cur = int((clean[0][0] - t0) / width)
    for i, (tt, vv) in enumerate(clean):
        b = int((tt - t0) / width)
        if b != cur:
            seg = clean[start:i]
            bins.append({
                "t": median([x[0] for x in seg]),
                "v": median([x[1] for x in seg]),
                "w": float(len(seg)),
                "start": start,
                "end": i,
            })
            start = i
            cur = b
    seg = clean[start:]
    bins.append({
        "t": median([x[0] for x in seg]),
        "v": median([x[1] for x in seg]),
        "w": float(len(seg)),
        "start": start,
        "end": len(clean),
    })
    return bins


def prefix(bins):
    n = len(bins)
    pw = [0.0] * (n + 1)
    pt = [0.0] * (n + 1)
    pv = [0.0] * (n + 1)
    ptt = [0.0] * (n + 1)
    ptv = [0.0] * (n + 1)
    pvv = [0.0] * (n + 1)
    for i, b in enumerate(bins):
        w, tt, vv = b["w"], b["t"], b["v"]
        pw[i + 1] = pw[i] + w
        pt[i + 1] = pt[i] + w * tt
        pv[i + 1] = pv[i] + w * vv
        ptt[i + 1] = ptt[i] + w * tt * tt
        ptv[i + 1] = ptv[i] + w * tt * vv
        pvv[i + 1] = pvv[i] + w * vv * vv
    return pw, pt, pv, ptt, ptv, pvv


def fit_sse(P, i, j):
    pw, pt, pv, ptt, ptv, pvv = P
    w = pw[j] - pw[i]
    if w <= 0 or j - i <= 1:
        return 0.0, 0.0, (pv[j] - pv[i]) / w if w else 0.0
    st = pt[j] - pt[i]
    sv = pv[j] - pv[i]
    stt = ptt[j] - ptt[i]
    stv = ptv[j] - ptv[i]
    svv = pvv[j] - pvv[i]
    sxx = stt - st * st / w
    sxy = stv - st * sv / w
    syy = svv - sv * sv / w
    if sxx <= 1e-12:
        return max(syy, 0.0), 0.0, sv / w
    slope = sxy / sxx
    inter = (sv - slope * st) / w
    sse = syy - sxy * sxy / sxx
    return max(sse, 0.0), slope, inter


def segment_boundaries(bins, sigma):
    n = len(bins)
    if n < 6:
        return []
    P = prefix(bins)
    sig = max(sigma, 1e-9)
    penalty = 14.0 * math.log(max(n, 3))
    min_len = 3
    inf = float("inf")
    dp = [inf] * (n + 1)
    prev = [-1] * (n + 1)
    dp[0] = 0.0
    for j in range(min_len, n + 1):
        for i in range(0, j - min_len + 1):
            if dp[i] == inf:
                continue
            if i != 0 and i < min_len:
                continue
            sse, _, _ = fit_sse(P, i, j)
            cost = dp[i] + sse / (sig * sig) + penalty
            if cost < dp[j]:
                dp[j] = cost
                prev[j] = i
    if prev[n] < 0:
        return []
    bounds = []
    j = n
    while j > 0:
        i = prev[j]
        if i > 0:
            bounds.append(i)
        j = i
    return sorted(bounds)


def wmedian_bins(bins):
    if not bins:
        return 0.0
    vals = []
    for b in bins:
        vals.extend([b["v"]] * max(1, int(round(b["w"]))))
    return median(vals)


def solve_case(t, v):
    if len(t) != len(v) or not t:
        return {"label": "insufficient_data", "onset_time": None}
    active = detect_active(t, v)
    if len(active) < 15 or active[-1][0] - active[0][0] < 14.0:
        return {"label": "insufficient_data", "onset_time": None}
    clean = remove_glitches(active)
    if len(clean) < 3:
        return {"label": "insufficient_data", "onset_time": None}
    bins = make_bins(clean)
    if len(bins) < 4:
        return {"label": "no_change", "onset_time": None}
    bin_vals = [b["v"] for b in bins]
    resid = []
    for i, val in enumerate(bin_vals):
        lo = max(0, i - 2)
        hi = min(len(bin_vals), i + 3)
        resid.append(val - median(bin_vals[lo:hi]))
    sigma_bin = mad_sigma(resid)
    raw_resid = []
    for b in bins:
        for _, vv in clean[b["start"]:b["end"]]:
            raw_resid.append(vv - b["v"])
    sigma_raw = mad_sigma(raw_resid)
    med_count = max(1.0, median([b["w"] for b in bins]))
    diffs = []
    for i in range(1, len(clean)):
        dt = clean[i][0] - clean[i - 1][0]
        if 0 < dt <= 3.0:
            diffs.append(clean[i][1] - clean[i - 1][1])
    sigma_diff = mad_sigma(diffs) / math.sqrt(2.0) if diffs else 0.0
    sigma = max(sigma_bin, sigma_raw / math.sqrt(med_count), sigma_diff, 1e-9)
    scale = max(median([x[1] for x in clean]), 1e-9)
    thr = max(5.0 * sigma, 0.04 * scale)
    P = prefix(bins)
    bounds = segment_boundaries(bins, sigma)
    sse0 = fit_sse(P, 0, len(bins))[0]

    def eval_candidate(b):
        if b <= 0 or b >= len(bins):
            return None
        pre_bins = bins[:b]
        post_bins = bins[b:]
        pre_count = sum(x["w"] for x in pre_bins)
        post_count = sum(x["w"] for x in post_bins)
        pre_first = clean[0][0]
        pre_last = clean[bins[b - 1]["end"] - 1][0]
        post_first = clean[bins[b]["start"]][0]
        post_last = clean[-1][0]
        if pre_count < 6 or post_count < 7:
            return None
        if pre_last - pre_first < 10.0 or post_last - post_first < 14.0:
            return None
        _, pre_slope, pre_inter = fit_sse(P, 0, b)
        baseline = pre_slope * pre_last + pre_inter
        _, post_slope, _ = fit_sse(P, b, len(bins))
        tail_n = max(3, int(math.ceil(len(post_bins) * 0.25)))
        end_level = wmedian_bins(post_bins[-tail_n:])
        peak_level = quantile([x["v"] for x in post_bins], 0.9)
        mid_bins = post_bins[len(post_bins) // 3: max(len(post_bins) // 3 + 1, (2 * len(post_bins)) // 3)]
        mid_level = wmedian_bins(mid_bins)
        late_start = b + max(0, len(post_bins) // 2)
        _, late_slope, _ = fit_sse(P, late_start, len(bins)) if len(bins) - late_start >= 2 else (0.0, post_slope, 0.0)
        init_level = wmedian_bins(post_bins[:min(3, len(post_bins))])
        _, init_slope, _ = fit_sse(P, b, min(len(bins), b + 5))
        departed_now = init_level > baseline + 0.5 * thr or (
            init_slope > 0 and init_level + init_slope * min(14.0, post_last - post_first) > baseline + thr
        )
        if not departed_now:
            return None
        post_clean = clean[bins[b]["start"]:]
        spike_baseline = wmedian_bins(pre_bins)
        thr_spike = max(4.0 * sigma, 0.2 * abs(spike_baseline))
        elevated = [(tt, vv) for tt, vv in post_clean if vv > spike_baseline + thr_spike]
        episode = False
        peak_episode = spike_baseline
        j = 0
        for i, (tt, vv) in enumerate(elevated):
            if j < i:
                j = i
            while j < len(elevated) and elevated[j][0] - tt <= 14.0:
                j += 1
            if j - i >= 3 and elevated[j - 1][0] - tt >= 1.5:
                episode = True
                peak_episode = max(peak_episode, quantile([x[1] for x in elevated[i:j]], 0.75))
                break
        recovery = [(tt, vv) for tt, vv in post_clean if vv <= spike_baseline + thr_spike]
        peak = peak_level - baseline
        end_diff = end_level - baseline
        recovered = end_level - spike_baseline <= max(thr, 0.35 * (peak_episode - spike_baseline)) and len(recovery) >= 3
        label = None
        if episode and peak_episode - spike_baseline > thr_spike and recovered:
            label = "spike_recovery"
        elif end_diff > thr:
            if late_slope > 0 and (end_level - mid_level) > 0.7 * thr:
                label = "sustained_rise"
            else:
                label = "step_stable"
        elif post_slope * max(post_last - post_first, 0.0) > thr and end_diff > 0.5 * thr:
            label = "sustained_rise"
        if label is None:
            return None
        pw, _, pv, _, _, pvv = P
        def const_sse(i, j):
            w = pw[j] - pw[i]
            if w <= 0:
                return 0.0
            sv = pv[j] - pv[i]
            return max((pvv[j] - pvv[i]) - sv * sv / w, 0.0)
        if label == "step_stable":
            sse_model = fit_sse(P, 0, b)[0] + const_sse(b, len(bins))
        elif label == "spike_recovery":
            cuts = [b] + [x for x in bounds if x > b] + [len(bins)]
            sse_model = fit_sse(P, 0, b)[0] + sum(fit_sse(P, cuts[i], cuts[i + 1])[0] for i in range(len(cuts) - 1))
        else:
            sse_model = fit_sse(P, 0, b)[0] + fit_sse(P, b, len(bins))[0]
        improvement = (sse0 - sse_model) / (sigma * sigma)
        strength = max(peak, end_diff, post_slope * max(post_last - post_first, 0.0)) / thr
        return (b, label, baseline, strength, improvement)

    scored = []
    for b in bounds:
        cand = eval_candidate(b)
        if cand is not None:
            scored.append(cand)
    if not scored:
        for b in range(3, len(bins) - 2):
            cand = eval_candidate(b)
            if cand is not None and cand[4] > 25.0:
                scored.append(cand)
    best = max(scored, key=lambda c: (c[4], c[3])) if scored else None
    if best is not None:
        b, label, baseline, _, _ = best
        k0 = bins[b]["start"]
        k = k0
        onset = None
        if label == "spike_recovery":
            spike_baseline = wmedian_bins(bins[:b])
            thr_spike = max(4.0 * sigma, 0.2 * abs(spike_baseline))
            for i in range(max(1, k0 - 2), len(clean)):
                if clean[i][1] > spike_baseline + thr_spike:
                    nxt = [x[1] for x in clean[i:i + 3]]
                    if sum(1 for x in nxt if x > spike_baseline + thr_spike) >= 2:
                        k = i
                        break
        elif label == "sustained_rise":
            base_bins = bins[max(0, b - 25):max(0, b - 5)] or bins[:b]
            base0 = wmedian_bins(base_bins)
            onset_thr = max(2.0 * sigma_bin, 0.2 * thr)
            for j in range(max(0, b - 30), b + 1):
                window = bins[j:j + 3]
                if window and bins[j]["v"] > base0 + 0.5 * onset_thr and wmedian_bins(window) > base0 + onset_thr:
                    k = bins[j]["start"]
                    break
        if onset is None:
            onset = 0.5 * (clean[k - 1][0] + clean[k][0]) if 0 < k < len(clean) else clean[min(k, len(clean) - 1)][0]
        onset = min(max(onset, t[0]), t[-1])
        return {"label": label, "onset_time": float(onset)}
    # Insufficient-data rule C: clear upward departure only in the tail.
    if len(clean) >= 17:
        for m in range(2, 6):
            s = len(clean) - m
            pre = clean[:s]
            tail = clean[s:]
            if len(pre) < 15 or pre[-1][0] - pre[0][0] < 14.0:
                continue
            baseline = median([x[1] for x in pre[-10:]])
            pre_high = quantile([x[1] for x in pre], 0.9)
            tail_med = median([x[1] for x in tail])
            if tail_med <= max(baseline + thr, pre_high + 0.5 * thr):
                continue
            if min(x[1] for x in tail) <= baseline + 0.5 * thr:
                continue
            first_tail_t = tail[0][0]
            last_pre_full = max(tt for tt, _ in active if tt < first_tail_t)
            if active[-1][0] - 0.5 * (last_pre_full + first_tail_t) < 7.0:
                return {"label": "insufficient_data", "onset_time": None}
    return {"label": "no_change", "onset_time": None}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for fn in sorted(os.listdir(in_dir)):
        if not fn.endswith(".in"):
            continue
        with open(os.path.join(in_dir, fn), encoding="utf-8") as f:
            case = json.load(f)
        try:
            ans = solve_case(case["timestamps"], case["values"])
        except Exception:
            ans = {"label": "insufficient_data", "onset_time": None}
        if ans.get("label") not in LABELS:
            ans = {"label": "insufficient_data", "onset_time": None}
        stem = fn[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(ans) + "\n")


if __name__ == "__main__":
    main()
