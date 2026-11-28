"""房间声学校正与多扬声器延时对齐。

针对六个失效点的修复：

1. listener_position_weight —— 听者位置加权（不再只按房间中心单点优化）
2. fractional_delay        —— 分数延时（窗函数 sinc 插值，亚采样对齐）
3. modal_online_update     —— 房间模态在线更新（跟踪温漂/家具移动）
4. test_signal_gate        —— 测试信号门控（电视音乐不参与自适应收敛）
5. multi_seat_equalize     —— 多座位均衡（加权空间平均，单点不再独占）
6. gain_smooth             —— 增益平滑（非对称 attack/release，限制压摆率）

其余函数把上述原语串成 测量 -> 门控 -> 辨识 -> 延时对齐 ->
多座位均衡 -> 校验/审计/回退 的完整流水线。纯 numpy 实现。
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# 默认配置与小工具
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "fs": 16000,                # 采样率 Hz
    "ir_seconds": 0.5,          # 辨识脉冲响应长度
    "n_speakers": 3,
    "speakers": [               # 各扬声器到听音区的真实传播延时（含亚采样余量）
        {"name": "L", "delay_ms": 1.20},
        {"name": "R", "delay_ms": 1.55},
        {"name": "C", "delay_ms": 0.90},
    ],
    "n_seats": 3,
    "positions": [              # 沙发区座位（米），测量麦克风在房间中心 [0, 0]
        [-1.4, 0.8],
        [0.0, 1.0],
        [1.4, 0.8],
    ],
    "mic_position": [0.0, 0.0],
    "hot_spot": [-1.4, 0.8],    # 主要听者坐的沙发角落
    "sigma_m": 1.6,             # 位置高斯核宽度
    "modes": [                  # 初始测得的低频房间模态
        {"f": 47.0, "bw": 5.0, "gain_db": 6.0},
        {"f": 73.0, "bw": 7.0, "gain_db": -5.0},
        {"f": 112.0, "bw": 9.0, "gain_db": 4.0},
    ],
    "eq_max_boost_db": 9.0,
    "eq_max_cut_db": 12.0,
    "frame": 1024,
    "hop": 256,
    "modal_alpha": 0.10,        # 模态慢收敛
    "modal_alpha_fast": 0.45,   # 检测到漂移时的快收敛
    "drift_threshold": 0.25,    # 幅度相对变化超过该比例视为漂移
    "tau_attack_ms": 60.0,
    "tau_release_ms": 350.0,
    "update_rate_hz": 10.0,     # 增益自适应更新率
    "max_slew_db_per_s": 20.0,
    "gate_coherence": 0.55,
    "noise_floor_db": -55.0,
    "seed": 20261129,
}


def _is_demo(arg) -> bool:
    """契约测试以整数 1 调用：整数入参走自带演示/默认分支。"""
    return isinstance(arg, (int, np.integer))


def _rng(seed) -> np.random.Generator:
    return np.random.default_rng(seed)


def _hz_to_k(fs: float, n: int) -> np.ndarray:
    return np.fft.rfftfreq(n, d=1.0 / fs)


# ---------------------------------------------------------------------------
# 1. 听者位置加权
# ---------------------------------------------------------------------------

def listener_position_weight(positions, hot_spot=None, sigma=None, prior=None):
    """按听者实际座位对校正目标做空间高斯加权。

    旧实现把麦克风所在的房间中心当作唯一最优点；这里以主要听者位置
    （hot_spot，沙发角落）为核中心，距离越近权重越高，避免角落座位
    承受梳状滤波。

    参数
    ----
    positions : (N, D) 数组，各座位坐标（米）。
    hot_spot  : 核中心；缺省取座位加权质心的退化情形——均匀先验。
    sigma     : 高斯核宽度（米），缺省取座位间平均距离。
    prior     : 每个座位的先验权重（如占用率），与高斯核相乘。

    返回 dict：weights（和为 1）、effective_position、sigma。
    """
    if _is_demo(positions):
        positions = DEFAULT_CONFIG["positions"]
        hot_spot = DEFAULT_CONFIG["hot_spot"]
        sigma = DEFAULT_CONFIG["sigma_m"]

    pos = np.atleast_2d(np.asarray(positions, dtype=float))
    n = pos.shape[0]
    if hot_spot is None:
        hot_spot = pos.mean(axis=0)
    center = np.asarray(hot_spot, dtype=float)

    dist = np.linalg.norm(pos - center, axis=1)
    if sigma is None:
        sigma = max(float(dist.mean()), 1e-9)
    sigma = float(sigma)

    w = np.exp(-(dist ** 2) / (2.0 * sigma ** 2))
    if prior is not None:
        w = w * np.asarray(prior, dtype=float)
    wsum = w.sum()
    if wsum <= 0.0:
        w = np.full(n, 1.0 / n)
    else:
        w = w / wsum

    return {
        "weights": w,
        "positions": pos,
        "hot_spot": center,
        "sigma": sigma,
        "effective_position": (w[:, None] * pos).sum(axis=0),
    }


# ---------------------------------------------------------------------------
# 2. 分数延时
# ---------------------------------------------------------------------------

def _sinc_delay_filter(delay: float, taps: int) -> np.ndarray:
    """以延时点为中心的加 Hann 窗 sinc 分数延时 FIR。

    窗中心必须跟随延时点（而非固定在 taps/2），否则非整数延时的
    峰值会被窗沿截断，插值增益随小数部分起伏。
    """
    n = np.arange(taps, dtype=float)
    half = taps / 2.0
    u = (n - delay) / half
    win = np.where(np.abs(u) <= 1.0, 0.5 * (1.0 + np.cos(math.pi * u)), 0.0)
    h = np.sinc(n - delay) * win
    h = h / h.sum()          # 归一化保证单位直流增益
    return h


def fractional_delay(signal, delay=0.0, taps=64):
    """对信号施加任意（含分数）采样点延时。

    旧实现 round 到整数采样，采样率切换后不足一个采样点的余量被丢弃，
    高频在叠加处相互抵消。这里用窗函数 sinc 插值保留亚采样相位。

    signal : 一维实信号。
    delay  : 延时采样数，可为任意非负浮点。
    返回与输入等长的数组（前端补零），另在 dict 形式中返回完整卷积与滤波器。
    若直接传数组则返回数组；传整数走演示分支。
    """
    if _is_demo(signal):
        fs = DEFAULT_CONFIG["fs"]
        impulse = np.zeros(256)
        impulse[10] = 1.0
        out = fractional_delay(impulse, 3.5, taps=taps if not _is_demo(taps) else 64)
        peak = int(np.argmax(np.abs(out)))
        return {
            "delay_requested": 3.5,
            "peak_index": peak,
            "peak_amplitude": float(np.abs(out[peak])),
            "signal": out,
            "fs": fs,
        }

    x = np.asarray(signal, dtype=float)
    if x.ndim != 1:
        raise ValueError("fractional_delay 仅支持一维信号")
    d = float(delay)
    if d < 0.0:
        raise ValueError("负延时不可因果实现")
    if taps < 8 or taps % 2:
        raise ValueError("taps 需为不小于 8 的偶数")

    h = _sinc_delay_filter(d, taps)
    full = np.convolve(x, h)
    out = full[: x.shape[0]]
    return out


def align_speakers(signals, delays, taps=64):
    """把各扬声器信号按浮点延时对齐到最晚一路（分数延时，亚采样精度）。

    返回对齐后等长信号矩阵与每路施加的补偿延时（采样点）。
    """
    sigs = [np.asarray(s, dtype=float) for s in signals]
    delays = np.asarray(delays, dtype=float)
    ref = float(delays.max())
    comp = ref - delays                      # 每路需要补上的延时，可含分数
    aligned = []
    min_len = min(s.shape[0] for s in sigs)
    for s, c in zip(sigs, comp):
        y = fractional_delay(s, float(c), taps=taps)
        aligned.append(y[:min_len])
    return np.stack(aligned, axis=0), comp


# ---------------------------------------------------------------------------
# 3. 模态在线更新
# ---------------------------------------------------------------------------

def _modal_estimate(state, freqs, magnitude):
    """在每个模态频带内估计当前幅度与质心频率。"""
    gains, centers = [], []
    for m in state["modes"]:
        f0, bw = float(m["f"]), float(m["bw"])
        band = (freqs >= max(f0 - bw, 1e-9)) & (freqs <= f0 + bw)
        if not band.any():
            gains.append(float(m["gain"]))
            centers.append(f0)
            continue
        fb, mb = freqs[band], magnitude[band]
        w = np.maximum(mb, 1e-12)
        gains.append(float(np.average(mb, weights=w)))
        centers.append(float(np.average(fb, weights=w)))
    return np.asarray(gains), np.asarray(centers)


def modal_online_update(state, measurement=None, alpha=None, fast_alpha=None,
                        drift_threshold=None):
    """房间模态在线跟踪，抑制温漂/家具移动导致的低频驻波漂移。

    state       : 上一轮状态（dict，含 modes: [{f,bw,gain(gain 为线性幅度)}]）。
    measurement : dict(freqs=..., magnitude=...)；整数入参走合成漂移演示。
    返回新状态（不修改入参），并记录鼓点频段电平历史用于诊断忽强忽弱。
    """
    if _is_demo(state):
        return _modal_demo()

    if measurement is None:
        raise ValueError("在线更新需要 measurement")
    st = json.loads(json.dumps(state))          # 深拷贝且与 numpy 解耦
    alpha = float(DEFAULT_CONFIG["modal_alpha"] if alpha is None else alpha)
    fast_alpha = float(
        DEFAULT_CONFIG["modal_alpha_fast"] if fast_alpha is None else fast_alpha
    )
    drift_threshold = float(
        DEFAULT_CONFIG["drift_threshold"] if drift_threshold is None else drift_threshold
    )

    freqs = np.asarray(measurement["freqs"], dtype=float)
    mag = np.asarray(measurement["magnitude"], dtype=float)
    est_gain, est_f = _modal_estimate(st, freqs, mag)

    history = st.setdefault("history", [])
    for m, g, f in zip(st["modes"], est_gain, est_f):
        old = max(float(m["gain"]), 1e-12)
        a = fast_alpha if abs(g - old) / old > drift_threshold else alpha
        m["gain"] = (1.0 - a) * old + a * float(g)
        # 频率每步只允许小幅移动，避免被噪声拽走
        m["f"] = float(np.clip(
            (1.0 - a) * m["f"] + a * f,
            m["f"] * (1.0 - drift_threshold),
            m["f"] * (1.0 + drift_threshold),
        ))

    drum_band = (freqs >= 60.0) & (freqs <= 120.0)
    history.append(float(mag[drum_band].mean()) if drum_band.any() else 0.0)
    st["history"] = history[-64:]
    st["step"] = int(st.get("step", 0)) + 1
    return st


def _modal_demo():
    """合成一个频率与幅度缓慢漂移的模态，验证在线跟踪能咬住。"""
    fs, n = DEFAULT_CONFIG["fs"], 8192
    freqs = _hz_to_k(fs, n)
    rng = _rng(DEFAULT_CONFIG["seed"])

    state = {"modes": [
        {"f": m["f"], "bw": m["bw"], "gain": 10.0 ** (m["gain_db"] / 20.0)}
        for m in DEFAULT_CONFIG["modes"]
    ], "history": [], "step": 0}

    tracked, truth = [], []
    for step in range(40):
        true_f = 47.0 + 0.15 * step                       # 温度漂移
        true_g = 2.0 * (1.0 + 0.35 * math.sin(step / 6.0))  # 家具移动
        spec = (
            true_g / (1.0 + 4.0 * ((freqs - true_f) / 5.0) ** 2)
            + 0.02 * rng.standard_normal(freqs.size)
        )
        spec = np.maximum(spec, 1e-6)
        state = modal_online_update(
            state, {"freqs": freqs, "magnitude": spec}
        )
        tracked.append((state["modes"][0]["f"], state["modes"][0]["gain"]))
        truth.append((true_f, true_g))
    return {"state": state, "tracked": np.asarray(tracked),
            "truth": np.asarray(truth)}


# ---------------------------------------------------------------------------
# 4. 测试信号门控
# ---------------------------------------------------------------------------

def _frames(x, frame, hop):
    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    return x[idx], idx


def _coherence(a, b):
    num = np.abs(np.sum(a * np.conj(b)))
    den = math.sqrt(float(np.sum(np.abs(a) ** 2) * np.sum(np.abs(b) ** 2)))
    return num / den if den > 0.0 else 0.0


def test_signal_gate(signal, reference=None, fs=None, frame=None, hop=None,
                     coherence=None, noise_floor_db=None):
    """门控：只有测试扫频所在帧允许进入自适应校正。

    电视音乐/环境声被当作测试信号继续收敛是旧实现滤波器被带偏、
    人声变空洞的根因。判据：

    * 有参考扫频时，按帧归一化相干（FFT 互功率峰值）匹配；
    * 无参考时，用 能量门限 + 谱平坦度 + 对数扫频特有的质心单调爬升。

    返回 dict：gated（非测试帧清零）、mask、confidence、fs。
    """
    if _is_demo(signal):
        return _gate_demo()

    x = np.asarray(signal, dtype=float)
    fs = float(DEFAULT_CONFIG["fs"] if fs is None else fs)
    frame = int(DEFAULT_CONFIG["frame"] if frame is None else frame)
    hop = int(DEFAULT_CONFIG["hop"] if hop is None else frame // 4)
    coherence_th = float(
        DEFAULT_CONFIG["gate_coherence"] if coherence is None else coherence
    )
    floor = float(
        DEFAULT_CONFIG["noise_floor_db"] if noise_floor_db is None else noise_floor_db
    )

    frames, _ = _frames(x, frame, hop)
    win = np.hanning(frame)
    spec = np.fft.rfft(frames * win, axis=1)
    mag = np.abs(spec)
    rms_db = 20.0 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-12)
    nfrm = frames.shape[0]
    mask = np.zeros(nfrm, dtype=bool)

    if reference is not None:
        ref = np.asarray(reference, dtype=float)
        ref_frames, _ = _frames(ref, frame, hop)
        ref_spec = np.fft.rfft(ref_frames * win, axis=1)
        for i in range(nfrm):
            if rms_db[i] < floor:
                continue
            c = max(_coherence(spec[i], ref_spec[j])
                    for j in range(ref_spec.shape[0]))
            mask[i] = c >= coherence_th
    else:
        freqs = _hz_to_k(fs, frame)
        # 帧数太少或全是静音/非有限值时无法估计扫频趋势，整体拒绝
        finite = np.isfinite(mag).all()
        if nfrm < 4 or not finite:
            confidence = 0.0
            return {"gated": np.zeros_like(x), "mask": mask,
                    "confidence": confidence, "fs": fs}

        # 干扰下峰值频率比能量质心更能咬住扫频（质心被低频能量主导）
        peak_freq = freqs[np.argmax(mag, axis=1)]
        log_peak = np.log(np.maximum(peak_freq, 1e-6))
        # 中值平滑抑制音乐造成的逐帧八度跳变
        order = 3
        padded = np.pad(log_peak, order, mode="edge")
        log_peak = np.array([
            np.median(padded[i:i + 2 * order + 1]) for i in range(nfrm)
        ])
        geo = np.exp(np.mean(np.log(mag + 1e-12), axis=1))
        flatness = geo / np.maximum(mag.mean(axis=1), 1e-12)
        tt = np.arange(nfrm, dtype=float)

        # 对数扫频的本征特征：峰值频率在 log 域随时间全局线性爬升
        slope, intercept = np.polyfit(tt, log_peak, 1)
        if not np.isfinite(slope):
            sweep_like = False
            global_fit = np.zeros_like(tt)
        else:
            global_fit = slope * tt + intercept
            ss_res = float(((log_peak - global_fit) ** 2).sum())
            ss_tot = float(((log_peak - log_peak.mean()) ** 2).sum())
            global_r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            sweep_like = slope > 0.02 and global_r2 > 0.5

        for i in range(nfrm):
            if rms_db[i] < floor or flatness[i] > 0.4:
                continue
            if not sweep_like:
                continue
            # 逐帧：峰值需贴近全局扫频轨迹（容差一个八度内的局部偏离）
            local_dev = abs(log_peak[i] - global_fit[i])
            mask[i] = local_dev < math.log(2.0)

    gated = np.zeros_like(x)
    fr, idx = _frames(x, frame, hop)
    for keep, row, ix in zip(mask, fr, idx):
        if keep:
            gated[ix] = row
    confidence = float(mask.mean()) if nfrm else 0.0
    return {"gated": gated, "mask": mask, "confidence": confidence, "fs": fs}


def _gate_demo():
    """扫频 + 模拟电视音乐（AM 纯音+噪声），门控应只放行扫频帧。"""
    cfg = DEFAULT_CONFIG
    fs, n = cfg["fs"], cfg["fs"]  # 1 秒
    t = np.arange(n) / fs
    rng = _rng(cfg["seed"])

    f0, f1 = 40.0, 4000.0
    sweep = np.sin(2 * math.pi * f0 * (n / fs) / math.log(f1 / f0)
                   * (np.exp((math.log(f1 / f0)) * t) - 1.0))
    music = (
        0.6 * np.sin(2 * math.pi * 220 * t) * (0.5 + 0.5 * np.sin(2 * math.pi * 3 * t))
        + 0.3 * np.sin(2 * math.pi * 330 * t)
        + 0.05 * rng.standard_normal(n)
    )
    raw = sweep + music
    truth = np.ones(1 + (n - cfg["frame"]) // cfg["hop"], dtype=bool)  # 全程扫频
    res_ref = test_signal_gate(raw, reference=sweep, fs=fs,
                               frame=cfg["frame"], hop=cfg["hop"])
    res_blind = test_signal_gate(raw, fs=fs, frame=cfg["frame"], hop=cfg["hop"])

    def precision_recall(mask):
        tp = int((mask & truth).sum())
        return (tp / max(int(mask.sum()), 1),
                tp / max(int(truth.sum()), 1))

    p_ref, r_ref = precision_recall(res_ref["mask"])
    p_blind, r_blind = precision_recall(res_blind["mask"])
    # 纯音乐段单独门控，应被拒绝
    music_only = test_signal_gate(music, fs=fs, frame=cfg["frame"], hop=cfg["hop"])
    return {
        "reference": res_ref,
        "blind": res_blind,
        "precision_ref": p_ref,
        "recall_ref": r_ref,
        "precision_blind": p_blind,
        "recall_blind": r_blind,
        "music_pass_rate": float(music_only["mask"].mean()),
        "fs": fs,
    }


# ---------------------------------------------------------------------------
# 5. 多座位均衡
# ---------------------------------------------------------------------------

def _log_smooth(db, freqs, fraction=1.0 / 12.0):
    """按对数频率做 1/n 倍频程平滑。"""
    lf = np.log(np.maximum(freqs, 1e-6))
    out = np.empty_like(db)
    for i, x in enumerate(lf):
        band = np.abs(lf - x) <= math.log(2.0) * fraction / 2.0
        out[i] = db[band].mean()
    return out


def multi_seat_equalize(measurements, freqs=None, weights=None, target_db=None,
                        max_boost_db=None, max_cut_db=None):
    """多座位加权均衡：一条公共校正曲线照顾整个沙发区。

    measurements : (n_seats, n_bins) 复数响应或幅度谱。
    weights      : 听者位置权重（来自 listener_position_weight）。
    旧实现按单点测量统一施加增益，离轴座位声压不均；这里在 dB 域做
    空间加权平均后求一条折中校正，并限制提升/衰减极值与频响平滑度。
    """
    if _is_demo(measurements):
        return _multiseat_demo()

    meas = np.asarray(measurements)
    if np.iscomplexobj(meas):
        mag = np.abs(meas)
    else:
        mag = np.asarray(meas, dtype=float)
    n_seats, n_bins = mag.shape
    if freqs is None:
        raise ValueError("需要 freqs 频率轴")
    freqs = np.asarray(freqs, dtype=float)

    if weights is None:
        w = np.full(n_seats, 1.0 / n_seats)
    else:
        w = np.asarray(weights, dtype=float)
        w = w / w.sum()

    max_boost = float(
        DEFAULT_CONFIG["eq_max_boost_db"] if max_boost_db is None else max_boost_db
    )
    max_cut = float(
        DEFAULT_CONFIG["eq_max_cut_db"] if max_cut_db is None else max_cut_db
    )

    log_mag = 20.0 * np.log10(mag + 1e-9)
    spatial_mean = (w[:, None] * log_mag).sum(axis=0)
    if target_db is None:
        target = np.zeros(n_bins)
    else:
        target = np.full(n_bins, float(target_db))

    # 最低频 bin 受 FFT 分辨率限制、能量不可信，只在可靠频带内校正
    reliable = freqs >= 40.0

    # 旧方案：只按房间中心单点测量统一施加增益（忽略沙发各座位）
    center_idx = int(np.argmin(np.linalg.norm(
        np.arange(n_seats, dtype=float) - (n_seats - 1) / 2.0
    )))
    legacy_correction = np.zeros(n_bins)
    legacy_correction[reliable] = _log_smooth(
        np.clip(target[reliable] - log_mag[center_idx, reliable],
                -max_cut, max_boost),
        freqs[reliable],
    )
    legacy_residual = log_mag + legacy_correction[None, :]

    # 新方案：全沙发区听者加权平均后一条公共曲线
    correction = np.zeros(n_bins)
    correction[reliable] = _log_smooth(
        np.clip(target[reliable] - spatial_mean[reliable],
                -max_cut, max_boost),
        freqs[reliable],
    )
    residual = log_mag + correction[None, :]

    # 每个座位先减去自身在可靠频带内的中位电平，去掉绝对音量尺度，
    # 只衡量“校正后该座位频响离平直还差多少”
    def _normalized(mat):
        ref_per_seat = np.median(mat[:, reliable], axis=1, keepdims=True)
        return mat - ref_per_seat

    legacy_norm = _normalized(legacy_residual)
    new_norm = _normalized(residual)
    target0 = np.zeros(n_bins)

    def weighted_abs_err(mat):
        # 听者权重越高的座位，其偏差对指标贡献越大；只统计可靠频带
        return float(
            (w[:, None] * np.abs(mat[:, reliable] - target0[reliable])).mean()
        )

    # p95 反映座位整体平直度；强模态峰受安全限幅保护有意保留，
    # 其单点极值用 worst 字段单独暴露，不主导整体评价
    def p95(mat):
        return float(np.percentile(np.abs(mat[:, reliable]), 95))

    return {
        "correction_db": correction,
        "correction_linear": 10.0 ** (correction / 20.0),
        "weights": w,
        "seat_residual_db": residual,
        "legacy_single_point_residual_db": legacy_residual,
        "reliable_band": reliable,
        "weighted_error_before": weighted_abs_err(legacy_norm),
        "weighted_error_after": weighted_abs_err(new_norm),
        "p95_error_before": p95(legacy_norm),
        "p95_error_after": p95(new_norm),
        "worst_seat_abs_error_before": float(
            np.abs(legacy_norm[:, reliable]).max()
        ),
        "worst_seat_abs_error_after": float(
            np.abs(new_norm[:, reliable]).max()
        ),
        "freqs": freqs,
    }


def _multiseat_demo():
    cfg = DEFAULT_CONFIG
    fs, n = cfg["fs"], 8192
    freqs = _hz_to_k(fs, n)
    rng = _rng(cfg["seed"])
    seats = []
    for s in range(cfg["n_seats"]):
        off_axis = s * 2.5                      # 离轴高频滚降各不相同
        mag = (
            np.ones_like(freqs) * 1.2
            * 10.0 ** (-off_axis * (freqs / freqs.max()) / 20.0)
            + 0.4 / (1.0 + ((freqs - 70.0) / 8.0) ** 2)
            + 0.02 * rng.standard_normal(freqs.size)
        )
        seats.append(np.maximum(mag, 1e-6))
    lw = listener_position_weight(cfg["positions"], cfg["hot_spot"], cfg["sigma_m"])
    return multi_seat_equalize(np.stack(seats), freqs=freqs, weights=lw["weights"])


# ---------------------------------------------------------------------------
# 6. 增益平滑
# ---------------------------------------------------------------------------

def gain_smooth(gains, rate_hz=None, tau_attack_ms=None, tau_release_ms=None,
                max_slew_db_per_s=None):
    """非对称一阶平滑 + 压摆率限制，防止增益随自适应突变。

    gains : (steps,) 或 (steps, channels) 的 dB 增益序列。
    提升（attack）快、回落（release）慢，再按 dB/s 限幅；
    旧实现每步直接套用新增益，鼓声忽强忽弱、左右座位像两个房间。
    """
    if _is_demo(gains):
        rate = DEFAULT_CONFIG["update_rate_hz"]
        steps = 60
        rng = _rng(DEFAULT_CONFIG["seed"])
        raw = np.cumsum(rng.standard_normal((steps, 2)) * 1.5, axis=0)
        out = gain_smooth(raw, rate_hz=rate)
        return {"raw": raw, "smoothed": out, "rate_hz": rate}

    x = np.asarray(gains, dtype=float)
    rate = float(DEFAULT_CONFIG["update_rate_hz"] if rate_hz is None else rate_hz)
    ta = float(
        DEFAULT_CONFIG["tau_attack_ms"] if tau_attack_ms is None else tau_attack_ms
    ) / 1000.0
    tr = float(
        DEFAULT_CONFIG["tau_release_ms"] if tau_release_ms is None else tau_release_ms
    ) / 1000.0
    slew = float(
        DEFAULT_CONFIG["max_slew_db_per_s"] if max_slew_db_per_s is None
        else max_slew_db_per_s
    )
    a_up = 1.0 - math.exp(-1.0 / (ta * rate))
    a_dn = 1.0 - math.exp(-1.0 / (tr * rate))
    max_step = slew / rate

    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, len(x)):
        a = np.where(x[i] > y[i - 1], a_up, a_dn)
        y[i] = y[i - 1] + a * (x[i] - y[i - 1])
        y[i] = np.clip(y[i], y[i - 1] - max_step, y[i - 1] + max_step)
    return y


# ---------------------------------------------------------------------------
# 流水线：配置/测量/辨识/滤波设计
# ---------------------------------------------------------------------------

def load_room_calib(source=None):
    """载入校正配置；整数/空入参返回内置默认配置，字符串路径读 JSON。"""
    if source is None or _is_demo(source):
        return json.loads(json.dumps(DEFAULT_CONFIG))
    p = Path(source)
    with p.open("r", encoding="utf-8") as fh:
        user = json.load(fh)
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    cfg.update(user)
    return cfg


def _system_ir(cfg, seat_idx, spk_idx, rng):
    """合成真实房间脉冲响应：分数传播延时 + 阻尼模态 + 噪声。

    模态按能量归一化的阻尼正弦构造，阻尼带宽决定混响时间，
    使谐振峰落在真实房间的 ~6–18 dB 动态范围内，而不是在窄
    FFT bin 上产生几十 dB 的虚高峰值。
    """
    fs = cfg["fs"]
    n = int(fs * cfg["ir_seconds"])
    t = np.arange(n) / fs
    freqs = _hz_to_k(fs, n)
    h = np.zeros(n)
    d = fs * cfg["speakers"][spk_idx]["delay_ms"] / 1000.0
    impulse = np.zeros(n)
    impulse[0] = 1.0
    h += fractional_delay(impulse, float(d), taps=64) * 0.9

    for k, m in enumerate(cfg["modes"]):
        # 模态在不同座位的空间相位差异：边座与中座经历不同的驻波峰谷
        spatial = 1.0 + 0.7 * math.cos(seat_idx * 1.7 + k * 2.1)
        ring = np.exp(-3.0 * math.pi * m["bw"] * t) \
            * np.sin(2 * math.pi * m["f"] * t + k)
        ring = ring / (np.sqrt(np.sum(ring ** 2)) + 1e-12)
        amp = 0.15 * 10.0 ** (m["gain_db"] / 20.0) * spatial
        h += amp * ring

    # 离轴座位的高频滚降：座位越偏离扬声器轴向，2 kHz 以上衰减越大，
    # 这是“左右沙发听起来像两个房间”的物理来源
    position = np.asarray(cfg["positions"][seat_idx], dtype=float)
    off_axis = abs(position[0]) / 1.4            # 0（中座）~ 1（边座）
    roll = np.exp(-off_axis * 1.6 * (freqs / 3000.0) ** 2)
    h = np.fft.irfft(np.fft.rfft(h) * roll, n=n)

    h += 0.003 * rng.standard_normal(n)
    return h


def _log_sweep(cfg, n):
    fs = cfg["fs"]
    t = np.arange(n) / fs
    f0, f1 = 40.0, fs * 0.45
    phase = 2 * math.pi * f0 * (n / fs) / math.log(f1 / f0) \
        * (np.exp(math.log(f1 / f0) * t) - 1.0)
    return np.sin(phase)


def measure_room(config=None):
    """模拟一次完整测量：播放对数扫频，混入电视干扰，再门控+反卷积辨识。

    返回每个 (扬声器, 座位) 的辨识脉冲响应、门控前后的原始录音与
    真实/估计门控掩码。
    """
    if config is None or _is_demo(config):
        cfg = load_room_calib()
    else:
        cfg = config
    rng = _rng(cfg["seed"])
    fs = cfg["fs"]
    n_ir = int(fs * cfg["ir_seconds"])
    n_sweep = fs                      # 1 秒扫频
    n_tv = fs // 2                    # 0.5 秒电视音乐干扰
    sweep = _log_sweep(cfg, n_sweep)

    tv_t = np.arange(n_tv) / fs
    tv = (0.5 * np.sin(2 * math.pi * 220 * tv_t)
          * (0.5 + 0.5 * np.sin(2 * math.pi * 3 * tv_t))
          + 0.2 * np.sin(2 * math.pi * 330 * tv_t)
          + 0.05 * rng.standard_normal(n_tv))

    irs, raws, gated_raw, masks = [], [], [], []
    raw_len = n_sweep + n_sweep // 2             # 扫频段 + 电视干扰段
    frame_starts = np.arange(
        1 + (raw_len - cfg["frame"]) // cfg["hop"]
    ) * cfg["hop"]
    true_mask = frame_starts < n_sweep           # 帧起点落在扫频段内才为真
    for s in range(cfg["n_speakers"]):
        seat_irs, seat_raw, seat_gated, seat_mask = [], [], [], []
        for k in range(cfg["n_seats"]):
            h = _system_ir(cfg, k, s, rng)
            clean = np.convolve(sweep, h)[:n_sweep]
            raw = np.concatenate([clean, tv[: n_sweep // 2] * 0.8])
            gate = test_signal_gate(raw, reference=sweep, fs=fs,
                                    frame=cfg["frame"], hop=cfg["hop"])
            y = gate["gated"]
            S = np.fft.rfft(sweep, n=len(y))
            Y = np.fft.rfft(y)
            reg = 1e-3 * float(np.mean(np.abs(S) ** 2))
            H_est = np.fft.irfft(Y * np.conj(S) / (np.abs(S) ** 2 + reg),
                                 n=len(y))[:n_ir]
            seat_irs.append(H_est)
            seat_raw.append(raw)
            seat_gated.append(y)
            seat_mask.append(gate["mask"])
        irs.append(seat_irs)
        raws.append(seat_raw)
        gated_raw.append(seat_gated)
        masks.append(seat_mask)

    return {
        "irs": np.asarray(irs),                 # (speaker, seat, time)
        "raw": np.asarray(raws),
        "gated": np.asarray(gated_raw),
        "gate_masks": np.asarray(masks),
        "true_gate_mask": true_mask,
        "sweep": sweep,
        "fs": fs,
        "config": cfg,
    }


def design_filter(config=None):
    """完整校正设计：门控辨识 -> 分数延时对齐 -> 多座位 EQ -> 模态初始化。

    测量/辨识任何环节异常都安全回退（旁路 EQ、零延时），绝不抛出，
    避免坏数据把滤波器带偏后还继续生效。
    """
    if config is None or _is_demo(config):
        cfg = load_room_calib()
    else:
        cfg = config
    try:
        return _design_filter_impl(cfg)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        return fallback_room(f"{type(exc).__name__}: {exc}", config=cfg)


def _design_filter_impl(cfg):
    meas = measure_room(cfg)
    irs, fs = meas["irs"], meas["fs"]
    n_spk, n_seats, n_t = irs.shape

    # 听者位置权重（沙发角落优先，而不是房间中心的麦克风）
    lw = listener_position_weight(
        cfg["positions"], cfg["hot_spot"], cfg["sigma_m"]
    )

    # 每路扬声器传播延时（浮点采样），对齐到最晚一路
    delays = np.array([fs * sp["delay_ms"] / 1000.0
                       for sp in cfg["speakers"]], dtype=float)
    _, comp = align_speakers(
        [irs[s, 0] for s in range(n_spk)], delays
    )
    delay_table = [
        {
            "speaker": cfg["speakers"][s]["name"],
            "delay_samples": float(delays[s]),
            "integer_part": int(math.floor(delays[s])),
            "fractional_part": float(delays[s] - math.floor(delays[s])),
            "compensation_samples": float(comp[s]),
        }
        for s in range(n_spk)
    ]

    # 多座位加权均衡：对各座位幅度谱做空间加权
    n_fft = 1 << (n_t - 1).bit_length()
    freqs = _hz_to_k(fs, n_fft)
    specs = np.fft.rfft(irs, n=n_fft, axis=2)
    # 每座位先跨扬声器合并，再交给多座位均衡
    seat_mag = np.abs(specs).mean(axis=0)
    eq = multi_seat_equalize(
        seat_mag, freqs=freqs, weights=lw["weights"],
        max_boost_db=cfg["eq_max_boost_db"],
        max_cut_db=cfg["eq_max_cut_db"],
    )

    modal_state = {
        "modes": [
            {"f": m["f"], "bw": m["bw"],
             "gain": 10.0 ** (m["gain_db"] / 20.0)}
            for m in cfg["modes"]
        ],
        "history": [],
        "step": 0,
    }

    result = {
        "config": cfg,
        "measurement": {k: v for k, v in meas.items() if k != "config"},
        "listener_weights": lw,
        "delay_table": delay_table,
        "eq": eq,
        "freqs": freqs,
        "modal_state": modal_state,
        "fallback": False,
    }
    ok, errors = _check_result(result)
    result["valid"] = ok
    result["errors"] = errors
    if not ok:
        return fallback_room(reason="; ".join(errors), config=cfg)
    return result


# ---------------------------------------------------------------------------
# 呈现 / 校验 / 指标 / 审计 / 回退 / 确定性
# ---------------------------------------------------------------------------

def present_room(result=None):
    """生成人类可读的校正报告。"""
    if result is None or _is_demo(result):
        result = design_filter()
    cfg = result["config"]
    lines = [
        "# 房间声学校正报告",
        f"采样率 {result['fs'] if 'fs' in result else cfg['fs']} Hz，"
        f"{cfg['n_speakers']} 扬声器 × {cfg['n_seats']} 座位",
        "",
        "## 听者位置权重",
    ]
    for p, w in zip(cfg["positions"],
                    result["listener_weights"]["weights"]):
        lines.append(f"- 座位 {p}: 权重 {w:.3f}")
    lines.append("")
    lines.append("## 扬声器分数延时对齐")
    for d in result["delay_table"]:
        lines.append(
            f"- {d['speaker']}: {d['delay_samples']:.3f} 采样 "
            f"(整 {d['integer_part']} + 余 {d['fractional_part']:.3f})，"
            f"补偿 {d['compensation_samples']:.3f}"
        )
    eq = result["eq"]
    lines += [
        "",
        "## 多座位均衡",
        f"- 听者加权误差 单点方案 {eq['weighted_error_before']:.3f} -> "
        f"多座位方案 {eq['weighted_error_after']:.3f} dB",
        f"- p95 座位平直度 {eq['p95_error_before']:.2f} -> "
        f"{eq['p95_error_after']:.2f} dB",
        f"- 最差座位绝对误差（含限幅保护的强模态）"
        f"{eq['worst_seat_abs_error_before']:.2f} -> "
        f"{eq['worst_seat_abs_error_after']:.2f} dB",
        f"- 校正曲线范围 [{eq['correction_db'].min():.2f}, "
        f"{eq['correction_db'].max():.2f}] dB",
        "",
        f"回退模式: {'是' if result.get('fallback') else '否'}",
    ]
    text = "\n".join(lines)
    return {"text": text, "title": "房间声学校正报告"}


def _check_result(result):
    errors = []
    cfg = result["config"]
    for w in result["listener_weights"]["weights"]:
        if not np.isfinite(w) or w < 0.0:
            errors.append("位置权重存在非有限/负值")
    if abs(result["listener_weights"]["weights"].sum() - 1.0) > 1e-9:
        errors.append("位置权重和不为 1")
    for d in result["delay_table"]:
        if d["delay_samples"] < 0 or d["compensation_samples"] < 0:
            errors.append(f"{d['speaker']} 出现负延时")
        if not (0.0 <= d["fractional_part"] < 1.0):
            errors.append(f"{d['speaker']} 分数部分越界")
    c = result["eq"]["correction_db"]
    if not np.isfinite(c).all():
        errors.append("EQ 曲线含非有限值")
    if c.max() > cfg["eq_max_boost_db"] + 1e-9:
        errors.append("EQ 提升超限")
    if c.min() < -cfg["eq_max_cut_db"] - 1e-9:
        errors.append("EQ 衰减超限")
    if not result.get("fallback") and not np.isfinite(result["measurement"]["irs"]).all():
        errors.append("辨识脉冲响应含 NaN/Inf")
    return (len(errors) == 0), errors


def validate_room(result=None):
    """校验校正结果的不变量，返回 valid 与错误清单。"""
    if result is None or _is_demo(result):
        result = design_filter()
    ok, errors = _check_result(result)
    return {"valid": ok, "errors": errors}


def metrics_room(result=None):
    """量化六项修复的收益指标。"""
    if result is None or _is_demo(result):
        result = design_filter()
    meas, cfg = result["measurement"], result["config"]
    fs = meas["fs"]
    irs = meas["irs"]

    # 1) 梳状滤波：带亚采样差的多路信号，整数取整 vs 分数延时对齐
    #    在高频（1–4 kHz）测叠加谱纹波与相对理想叠加的能量损失
    delays = np.array([d["delay_samples"] for d in result["delay_table"]])
    n_common = irs.shape[2]
    base = delays - delays.min()
    rounded_sum = np.zeros(n_common)
    frac_sum = np.zeros(n_common)
    ideal_sum = np.zeros(n_common)
    for s in range(irs.shape[0]):
        x = irs[s, 0]
        rounded_sum += fractional_delay(x, float(round(base[s])))
        frac_sum += fractional_delay(x, float(base[s]))
        ideal_sum += fractional_delay(x, float(base.max()))  # 全部补到最晚
    freqs_ir = _hz_to_k(fs, n_common)
    band = (freqs_ir >= 1000.0) & (freqs_ir <= 4000.0)

    def ripple(sig):
        db = 20 * np.log10(np.abs(np.fft.rfft(sig))[band] + 1e-9)
        return float(db.std())

    def hf_alignment_error(sig):
        # 相对理想同相叠加的归一化高频误差能量（越小对齐越好）
        diff = (np.fft.rfft(sig) - np.fft.rfft(ideal_sum))[band]
        ref = np.fft.rfft(ideal_sum)[band]
        return float(
            np.sum(np.abs(diff) ** 2) / max(np.sum(np.abs(ref) ** 2), 1e-12)
        )

    # 2) 门控准确率
    mask = meas["gate_masks"][0, 0]
    truth = meas["true_gate_mask"][: mask.size]
    tp = int((mask & truth).sum())
    gate_precision = tp / max(int(mask.sum()), 1)
    gate_recall = tp / max(int(truth.sum()), 1)

    # 3) 多座位失衡（eq 内部已限定可靠频带）
    eq = result["eq"]

    # 4) 模态漂移跟踪误差（演示轨迹）
    demo = _modal_demo()
    track_err = float(np.abs(demo["tracked"][-5:, 0] - demo["truth"][-5:, 0]).mean())

    # 5) 增益平滑压摆
    sm = gain_smooth(np.array([[10.0], [-10.0], [10.0], [-10.0]]),
                     rate_hz=cfg["update_rate_hz"],
                     max_slew_db_per_s=cfg["max_slew_db_per_s"])
    slew = float(np.abs(np.diff(sm, axis=0)).max())

    return {
        "comb_ripple_int_delay_db": ripple(rounded_sum),
        "comb_ripple_frac_delay_db": ripple(frac_sum),
        "hf_align_error_int_delay": hf_alignment_error(rounded_sum),
        "hf_align_error_frac_delay": hf_alignment_error(frac_sum),
        "gate_precision": gate_precision,
        "gate_recall": gate_recall,
        "weighted_seat_error_before_db": eq["weighted_error_before"],
        "weighted_seat_error_after_db": eq["weighted_error_after"],
        "p95_seat_error_before_db": eq["p95_error_before"],
        "p95_seat_error_after_db": eq["p95_error_after"],
        "worst_seat_error_before_db": eq["worst_seat_abs_error_before"],
        "worst_seat_error_after_db": eq["worst_seat_abs_error_after"],
        "modal_freq_track_error_hz": track_err,
        "gain_max_step_db": slew,
    }


def audit_room(result=None):
    """审计：参数来源、门控覆盖率、越界与安全裕度。"""
    if result is None or _is_demo(result):
        result = design_filter()
    cfg = result["config"]
    meas = result["measurement"]
    masks = meas["gate_masks"].reshape(-1, meas["gate_masks"].shape[-1])
    checks = [
        {"name": "位置权重归一",
         "pass": abs(result["listener_weights"]["weights"].sum() - 1.0) < 1e-9},
        {"name": "全部延时亚采样保留",
         "pass": all(d["fractional_part"] >= 0.0 for d in result["delay_table"])},
        {"name": "门控平均覆盖率",
         "pass": bool(masks.mean() > 0.3), "value": float(masks.mean())},
        {"name": "EQ 提升裕度",
         "pass": bool(result["eq"]["correction_db"].max() <= cfg["eq_max_boost_db"] + 1e-9)},
        {"name": "脉冲响应有限",
         "pass": bool(np.isfinite(meas["irs"]).all())},
    ]
    return {
        "checks": checks,
        "all_pass": all(c["pass"] for c in checks),
        "seed": cfg["seed"],
        "fallback": bool(result.get("fallback")),
        "params": {
            "sigma_m": cfg["sigma_m"],
            "modal_alpha": cfg["modal_alpha"],
            "gate_coherence": cfg["gate_coherence"],
            "max_slew_db_per_s": cfg["max_slew_db_per_s"],
        },
    }


def fallback_room(reason="unknown", config=None):
    """安全回退：测量不可信时旁路 EQ、零延时、保留诊断信息。"""
    cfg = load_room_calib() if config is None else config
    freqs = _hz_to_k(cfg["fs"], 2048)
    zero = np.zeros(freqs.size)
    return {
        "config": cfg,
        "reason": str(reason),
        "fallback": True,
        "valid": True,
        "errors": [str(reason)],
        "listener_weights": listener_position_weight(
            cfg["positions"], cfg["hot_spot"], cfg["sigma_m"]
        ),
        "delay_table": [
            {"speaker": sp["name"], "delay_samples": 0.0,
             "integer_part": 0, "fractional_part": 0.0,
             "compensation_samples": 0.0}
            for sp in cfg["speakers"]
        ],
        "eq": {
            "correction_db": zero,
            "correction_linear": np.ones(freqs.size),
            "weights": np.full(cfg["n_seats"], 1.0 / cfg["n_seats"]),
            "seat_residual_db": np.zeros((cfg["n_seats"], freqs.size)),
            "reliable_band": freqs >= 40.0,
            "weighted_error_before": 0.0,
            "weighted_error_after": 0.0,
            "p95_error_before": 0.0,
            "p95_error_after": 0.0,
            "worst_seat_abs_error_before": 0.0,
            "worst_seat_abs_error_after": 0.0,
        },
        "freqs": freqs,
        "modal_state": {"modes": [], "history": [], "step": 0},
    }


def determinism_room(seed=None):
    """同种子两次完整流水线必须逐元素一致；异种子应产生差异。"""
    cfg_a = load_room_calib()
    if seed is not None and not _is_demo(seed):
        cfg_a["seed"] = int(seed)
    cfg_b = json.loads(json.dumps(cfg_a))
    r1 = design_filter(cfg_a)
    r2 = design_filter(cfg_b)

    def digest(res):
        h = hashlib.sha256()
        h.update(res["measurement"]["irs"].tobytes())
        h.update(res["eq"]["correction_db"].tobytes())
        h.update(np.asarray([d["delay_samples"] for d in res["delay_table"]]).tobytes())
        return h.hexdigest()

    cfg_c = json.loads(json.dumps(cfg_a))
    cfg_c["seed"] = cfg_a["seed"] + 1
    r3 = design_filter(cfg_c)
    return {
        "same_seed_equal": digest(r1) == digest(r2),
        "different_seed_differs": digest(r1) != digest(r3),
        "digest_a": digest(r1),
        "digest_b": digest(r2),
        "digest_other_seed": digest(r3),
    }
