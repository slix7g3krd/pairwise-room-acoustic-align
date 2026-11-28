"""六个核心修复的 DSP 正确性测试。

契约测试只检查“返回非 None”；这里验证每个原语真正解决了
题目描述的失效点。全部用小尺寸信号，秒级跑完，纯 numpy。
"""

import math

import numpy as np
import pytest

import av.room_calib as mod


# --- 1. 听者位置加权 -------------------------------------------------------

def test_listener_weights_normalized_and_hot_spot_priority():
    positions = mod.DEFAULT_CONFIG["positions"]
    hot = mod.DEFAULT_CONFIG["hot_spot"]
    out = mod.listener_position_weight(positions, hot, sigma=1.6)
    w = out["weights"]
    assert w.shape == (3,)
    assert math.isclose(float(w.sum()), 1.0, abs_tol=1e-12)
    assert (w >= 0).all()
    # 离热点最近的座位（seat0）必须拿到最高权重，而不是房间中心
    assert int(np.argmax(w)) == 0
    assert w[0] > w[1] > w[2]
    # 有效位置应偏向热点一侧
    assert out["effective_position"][0] < 0.0


def test_listener_weights_symmetric_around_centroid():
    # 无热点时核中心取质心：对称共线点应得到对称权重，和为 1
    pts = [[0, 0], [1, 0], [2, 0]]
    out = mod.listener_position_weight(pts)
    w = out["weights"]
    assert math.isclose(float(w.sum()), 1.0, abs_tol=1e-12)
    assert math.isclose(float(w[0]), float(w[2]), abs_tol=1e-12)
    assert w[1] > w[0]


def test_listener_weights_prior_can_flatten():
    # 显式均匀先验 + 很宽的核 => 接近均匀权重
    pts = [[0, 0], [1, 0], [2, 0]]
    out = mod.listener_position_weight(pts, sigma=1e6,
                                       prior=np.ones(3))
    assert np.allclose(out["weights"], np.ones(3) / 3, atol=1e-6)


# --- 2. 分数延时 -----------------------------------------------------------

def test_fractional_delay_group_delay_accuracy():
    taps, n = 64, 1 << 14
    f = np.fft.rfftfreq(n)
    band = (np.arange(len(f)) > 4) & (np.arange(len(f)) < n // 3)
    errors = []
    for d in np.arange(0.0, 5.01, 0.25):
        h = mod.fractional_delay(np.r_[1.0, np.zeros(n - 1)], float(d), taps=taps)
        phase = np.unwrap(np.angle(np.fft.rfft(h)))
        group_delay = -np.polyfit(2 * np.pi * f[band], phase[band], 1)[0]
        errors.append(abs(group_delay - d))
    # 亚采样精度：群延时误差远小于一个采样点
    assert max(errors) < 0.25


def test_fractional_delay_preserves_dc_and_beats_integer_rounding():
    n = 256
    for d in (0.3, 0.7):
        h = mod.fractional_delay(np.r_[1.0, np.zeros(n - 1)], d, taps=64)
        assert math.isclose(float(h.sum()), 1.0, abs_tol=1e-9)

    # 高频叠加：分数延时必须比整数取整更接近理想同相叠加
    fs = 16000
    t = np.arange(fs) / fs
    sig = np.sin(2 * np.pi * 2500 * t) + 0.7 * np.sin(2 * np.pi * 3500 * t)
    d1, d2 = 1.20, 1.85
    ideal = 2 * mod.fractional_delay(sig, d2)
    frac = mod.fractional_delay(sig, d1) + mod.fractional_delay(sig, d2)
    rounded = (mod.fractional_delay(sig, round(d1))
               + mod.fractional_delay(sig, round(d2)))
    err_frac = np.sqrt(np.mean((frac - ideal) ** 2))
    err_round = np.sqrt(np.mean((rounded - ideal) ** 2))
    assert err_frac < err_round


def test_fractional_delay_rejects_negative():
    with pytest.raises(ValueError):
        mod.fractional_delay(np.zeros(8), -1.0)


# --- 3. 模态在线更新 -------------------------------------------------------

def test_modal_tracking_follows_drift():
    fs, n = mod.DEFAULT_CONFIG["fs"], 8192
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    rng = np.random.default_rng(0)
    state = {"modes": [{"f": 47.0, "bw": 5.0, "gain": 2.0}],
             "history": [], "step": 0}
    true_f = 47.0 + 0.2 * 30
    for step in range(30):
        f_now = 47.0 + 0.2 * step
        spec = 2.0 / (1.0 + 4.0 * ((freqs - f_now) / 5.0) ** 2) \
            + 0.01 * rng.standard_normal(freqs.size)
        state = mod.modal_online_update(
            state, {"freqs": freqs, "magnitude": np.maximum(spec, 1e-6)}
        )
    # 跟踪频率应咬住漂移后的真值，而不是停在初始 47 Hz
    assert abs(state["modes"][0]["f"] - true_f) < 3.0
    assert state["step"] == 30
    assert len(state["history"]) == 30


def test_modal_update_does_not_mutate_input():
    freqs = np.linspace(20, 300, 50)
    state = {"modes": [{"f": 50.0, "bw": 6.0, "gain": 1.0}],
             "history": [], "step": 0}
    snapshot = state["modes"][0].copy()
    mod.modal_online_update(
        state, {"freqs": freqs, "magnitude": np.ones_like(freqs)}
    )
    assert state["modes"][0] == snapshot


# --- 4. 测试信号门控 -------------------------------------------------------

def _sweep_and_music():
    cfg = mod.DEFAULT_CONFIG
    fs, n = cfg["fs"], cfg["fs"]
    t = np.arange(n) / fs
    rng = np.random.default_rng(cfg["seed"])
    f0, f1 = 40.0, 4000.0
    sweep = np.sin(
        2 * math.pi * f0 * (n / fs) / math.log(f1 / f0)
        * (np.exp(math.log(f1 / f0) * t) - 1.0)
    )
    music = (
        0.6 * np.sin(2 * math.pi * 220 * t)
        * (0.5 + 0.5 * np.sin(2 * math.pi * 3 * t))
        + 0.3 * np.sin(2 * math.pi * 330 * t)
        + 0.05 * rng.standard_normal(n)
    )
    return fs, cfg, sweep, music


def test_gate_rejects_music_but_passes_sweep_with_reference():
    fs, cfg, sweep, music = _sweep_and_music()
    kw = dict(fs=fs, frame=cfg["frame"], hop=cfg["hop"])
    music_gate = mod.test_signal_gate(music, **kw)
    # 纯电视音乐一帧都不得进入自适应收敛
    assert music_gate["mask"].sum() == 0

    raw = sweep + music
    ref_gate = mod.test_signal_gate(raw, reference=sweep, **kw)
    assert ref_gate["mask"].mean() > 0.6          # 扫频帧大部分被放行
    assert ref_gate["gated"].shape == raw.shape


def test_gate_blind_separates_sweep_from_music():
    fs, cfg, sweep, music = _sweep_and_music()
    kw = dict(fs=fs, frame=cfg["frame"], hop=cfg["hop"])
    sweep_gate = mod.test_signal_gate(sweep, **kw)
    music_gate = mod.test_signal_gate(music, **kw)
    assert sweep_gate["mask"].mean() > 0.5
    assert music_gate["mask"].sum() == 0


# --- 5. 多座位均衡 ---------------------------------------------------------

def test_multi_seat_reduces_error_vs_single_point():
    cfg = mod.DEFAULT_CONFIG
    fs, n = cfg["fs"], 8192
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    rng = np.random.default_rng(1)
    seats = []
    for s in range(cfg["n_seats"]):
        off = s * 2.5
        mag = (np.ones_like(freqs)
               * 10 ** (-off * (freqs / freqs.max()) / 20.0)
               + 0.4 / (1.0 + ((freqs - 70.0) / 8.0) ** 2)
               + 0.02 * rng.standard_normal(freqs.size))
        seats.append(np.maximum(mag, 1e-6))
    lw = mod.listener_position_weight(cfg["positions"], cfg["hot_spot"],
                                      cfg["sigma_m"])
    out = mod.multi_seat_equalize(np.stack(seats), freqs=freqs,
                                  weights=lw["weights"])
    assert out["weighted_error_after"] < out["weighted_error_before"]
    assert out["p95_error_after"] <= out["p95_error_before"]
    # 校正量必须被限制在安全范围
    assert out["correction_db"].max() <= cfg["eq_max_boost_db"] + 1e-9
    assert out["correction_db"].min() >= -cfg["eq_max_cut_db"] - 1e-9


def test_multi_seat_weights_sums_to_one():
    freqs = np.linspace(50, 4000, 100)
    meas = np.random.default_rng(2).uniform(0.5, 1.5, (3, 100))
    out = mod.multi_seat_equalize(meas, freqs=freqs,
                                  weights=np.array([0.5, 0.3, 0.2]))
    assert math.isclose(float(out["weights"].sum()), 1.0, abs_tol=1e-12)


# --- 6. 增益平滑 -----------------------------------------------------------

def test_gain_smooth_limits_slew_and_is_asymmetric():
    rate = 10.0
    raw = np.array([[10.0], [-10.0], [10.0], [-10.0]])
    out = mod.gain_smooth(raw, rate_hz=rate, max_slew_db_per_s=20.0)
    max_step = 20.0 / rate
    assert np.abs(np.diff(out, axis=0)).max() <= max_step + 1e-9
    # 平滑后不得有原始序列那样的瞬时跳变
    assert np.abs(np.diff(out, axis=0)).max() < np.abs(np.diff(raw, axis=0)).max()
    # 首值保持
    assert out[0, 0] == raw[0, 0]


def test_gain_smooth_attack_faster_than_release():
    rate = 10.0
    # 关闭压摆限制以隔离 attack/release 时间常数的非对称性
    kw = dict(rate_hz=rate, max_slew_db_per_s=1e9)
    up = mod.gain_smooth(np.array([0.0, 10.0]), **kw)
    down = mod.gain_smooth(np.array([0.0, -10.0]), **kw)
    # attack 时间常数小 => 第一步朝目标走得更多
    assert abs(up[1] - 0.0) > abs(down[1] - 0.0)


# --- 流水线集成 ------------------------------------------------------------

def test_design_filter_end_to_end_valid():
    res = mod.design_filter()
    assert res["valid"] is True
    assert res["errors"] == []
    assert np.isfinite(res["measurement"]["irs"]).all()
    # 分数延时表保留了亚采样余量
    for d in res["delay_table"]:
        assert 0.0 <= d["fractional_part"] < 1.0


def test_determinism_and_fallback():
    det = mod.determinism_room()
    assert det["same_seed_equal"] is True
    assert det["different_seed_differs"] is True

    fb = mod.fallback_room("test failure")
    assert fb["fallback"] is True and fb["valid"] is True
    assert np.all(fb["eq"]["correction_db"] == 0.0)   # 回退旁路 EQ
    assert all(d["delay_samples"] == 0.0 for d in fb["delay_table"])
