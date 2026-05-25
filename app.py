from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

from model import A2CAgent


STATE_DIM = 7
ACTION_DIM = 3
MODEL_PATH = Path("a2c_agent.pth")

STATE_LABELS = [
    ("Indoor Temperature", "Suhu ruang yang dipantau untuk menjaga kenyamanan."),
    ("Humidity Level", "Kelembapan udara di dalam bangunan."),
    ("Voltage Stability", "Kestabilan tegangan listrik sistem bangunan."),
    ("Electrical Current", "Arus listrik yang sedang digunakan."),
    ("Power Consumption", "Konsumsi daya total saat ini."),
    ("Occupancy Level", "Persentase okupansi atau jumlah penghuni."),
    ("Energy Efficiency Score", "Skor efisiensi energi yang ingin ditingkatkan."),
]

ACTION_META = {
    0: {
        "label": "Mode Hemat Energi",
        "short": "Hemat Energi",
        "description": "Mengurangi konsumsi energi saat kondisi relatif stabil.",
    },
    1: {
        "label": "Mode Kenyamanan Seimbang",
        "short": "Seimbang",
        "description": "Menjaga keseimbangan antara kenyamanan dan efisiensi.",
    },
    2: {
        "label": "Mode Kenyamanan Tinggi",
        "short": "Kenyamanan Tinggi",
        "description": "Memberi kontrol lebih kuat saat beban bangunan naik.",
    },
}

STATE_KEYS = [f"state_{idx}" for idx in range(STATE_DIM)]


# ==================================================
# Session and model helpers
# ==================================================
def default_state_range(index: int) -> tuple[float, float]:
    ranges = [
        (20.0, 32.0),
        (35.0, 75.0),
        (210.0, 240.0),
        (5.0, 35.0),
        (300.0, 1800.0),
        (0.0, 100.0),
        (0.0, 100.0),
    ]
    return ranges[index]


def initialize_session() -> None:
    rng = np.random.default_rng(42)

    if "episode" not in st.session_state:
        st.session_state.episode = 120
    if "state_seed" not in st.session_state:
        st.session_state.state_seed = 7
    if "last_simulation_note" not in st.session_state:
        st.session_state.last_simulation_note = "Siap menjalankan simulasi digital twin bangunan."
    if "reward_history" not in st.session_state:
        st.session_state.reward_history = simulated_training_curve(120)
    if "energy_savings_history" not in st.session_state:
        st.session_state.energy_savings_history = simulated_savings_curve(120)
    if "reward_trace" not in st.session_state:
        st.session_state.reward_trace = st.session_state.reward_history[-40:]
    if "simulation_action" not in st.session_state:
        st.session_state.simulation_action = None

    for idx, key in enumerate(STATE_KEYS):
        if key not in st.session_state:
            low, high = default_state_range(idx)
            st.session_state[key] = float(np.round(rng.uniform(low, high), 1))


@st.cache_resource(show_spinner=False)
def load_agent() -> A2CAgent:
    agent = A2CAgent(state_dim=STATE_DIM, action_dim=ACTION_DIM)
    agent.load_model(MODEL_PATH)
    return agent


def load_agent_safe() -> A2CAgent | None:
    try:
        return load_agent()
    except Exception as exc:  # noqa: BLE001
        st.warning(
            "Model checkpoint tidak bisa dimuat. Dashboard tetap berjalan dengan inferensi cadangan. "
            f"Detail: {exc}"
        )
        return None


def build_state_array() -> np.ndarray:
    return np.array([st.session_state[key] for key in STATE_KEYS], dtype=np.float32)


def clamp_state_values() -> None:
    for idx, key in enumerate(STATE_KEYS):
        low, high = default_state_range(idx)
        st.session_state[key] = float(np.clip(st.session_state[key], low, high))


def normalize_state(state: np.ndarray) -> np.ndarray:
    temperature, humidity, voltage, current, power, occupancy, efficiency = state
    normalized = np.array(
        [
            temperature / 40.0,
            humidity / 100.0,
            (voltage - 200.0) / 60.0,
            current / 50.0,
            power / 2500.0,
            occupancy / 100.0,
            efficiency / 100.0,
        ],
        dtype=np.float32,
    )
    return np.clip(normalized, 0.0, 1.0)


def generate_random_state(seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array(
        [
            rng.uniform(21.0, 31.0),
            rng.uniform(40.0, 75.0),
            rng.uniform(215.0, 238.0),
            rng.uniform(8.0, 32.0),
            rng.uniform(450.0, 1700.0),
            rng.uniform(5.0, 95.0),
            rng.uniform(35.0, 98.0),
        ],
        dtype=np.float32,
    )


def apply_simulation() -> None:
    st.session_state.state_seed += 1
    state = generate_random_state(st.session_state.state_seed)
    for idx, key in enumerate(STATE_KEYS):
        st.session_state[key] = float(np.round(state[idx], 1))
    clamp_state_values()


def request_run_simulation() -> None:
    st.session_state.simulation_action = "run"


def request_randomize_state() -> None:
    st.session_state.simulation_action = "randomize"


def process_simulation_action(agent: A2CAgent | None, state: np.ndarray, inference: dict) -> tuple[np.ndarray, dict]:
    action = st.session_state.simulation_action

    if action == "randomize":
        apply_simulation()
        st.session_state.last_simulation_note = "Kondisi bangunan diacak untuk simulasi baru."
        st.session_state.simulation_action = None
        state = build_state_array()
        inference = infer_decision(agent, state)
        return state, inference

    if action == "run":
        apply_simulation()
        state = build_state_array()
        inference = infer_decision(agent, state)
        st.session_state.episode += 1
        st.session_state.reward_trace.append(inference["reward"])
        st.session_state.reward_trace = st.session_state.reward_trace[-40:]
        st.session_state.reward_history.append(inference["reward"])
        st.session_state.energy_savings_history.append(
            max(0.0, inference["expected_savings"] + np.random.default_rng().uniform(-1.5, 1.5))
        )
        st.session_state.energy_savings_history = st.session_state.energy_savings_history[-120:]
        action_name = ACTION_META[inference["action"]]["label"]
        st.session_state.last_simulation_note = (
            f"Episode {st.session_state.episode}: {action_name} menghasilkan reward {inference['reward']:.2f}."
        )
        st.session_state.simulation_action = None
        return state, inference

    return state, inference


# ==================================================
# Scoring dan inferensi
# ==================================================
def building_comfort_score(state: np.ndarray) -> float:
    temperature, humidity, voltage, current, power, occupancy, efficiency = state
    temp_penalty = abs(temperature - 24.0) * 4.0
    humidity_penalty = abs(humidity - 55.0) * 1.0
    power_penalty = power / 55.0
    occupancy_adjustment = occupancy * 0.10
    efficiency_bonus = efficiency * 0.55
    electrical_penalty = max(0.0, 235.0 - voltage) * 0.9 + current * 0.2

    comfort = 100.0 - (temp_penalty + humidity_penalty + power_penalty + electrical_penalty)
    comfort += occupancy_adjustment + efficiency_bonus
    return float(np.clip(comfort, 0.0, 100.0))


def energy_pressure_score(state: np.ndarray) -> float:
    temperature, humidity, voltage, current, power, occupancy, efficiency = state
    pressure = (
        0.28 * (temperature - 20.0)
        + 0.20 * abs(humidity - 50.0)
        + 0.22 * max(0.0, 235.0 - voltage)
        + 0.12 * current
        + 0.0009 * power
        + 0.10 * occupancy
        - 0.35 * efficiency
    )
    return float(np.clip(pressure + 30.0, 0.0, 100.0))


def heuristic_probabilities(state: np.ndarray) -> np.ndarray:
    comfort = building_comfort_score(state)
    pressure = energy_pressure_score(state)
    occupancy = state[5]

    if pressure < 35 and occupancy < 30:
        probs = np.array([0.60, 0.28, 0.12])
    elif pressure < 65 or occupancy < 70:
        probs = np.array([0.20, 0.55, 0.25])
    else:
        probs = np.array([0.12, 0.30, 0.58])

    if comfort < 45:
        probs = np.array([0.10, 0.28, 0.62])

    return probs / probs.sum()


def estimate_reward(state: np.ndarray, action: int) -> float:
    comfort = building_comfort_score(state)
    pressure = energy_pressure_score(state)
    efficiency = state[6]
    occupancy = state[5]

    if comfort >= 70 and pressure < 45:
        preferred_action = 0
        action_bonus = {0: 5.0, 1: 2.0, 2: -0.8}
    elif occupancy >= 55 or pressure >= 55:
        preferred_action = 1
        action_bonus = {0: 1.0, 1: 4.6, 2: 2.4}
    else:
        preferred_action = 2
        action_bonus = {0: -1.0, 1: 2.0, 2: 5.1}

    alignment = 1.8 if action == preferred_action else -0.9
    reward = (0.055 * comfort) + (0.045 * efficiency) - (0.035 * pressure) + action_bonus[action] + alignment
    reward += 0.008 * occupancy
    return float(np.round(reward, 2))


def infer_decision(agent: A2CAgent | None, state: np.ndarray) -> dict:
    normalized = torch.tensor(normalize_state(state), dtype=torch.float32).unsqueeze(0)

    if agent is not None:
        with torch.no_grad():
            probs = agent.actor(normalized).squeeze(0).detach().cpu().numpy()
            value = float(agent.critic(normalized).item())
    else:
        probs = heuristic_probabilities(state)
        value = float((building_comfort_score(state) - energy_pressure_score(state)) / 10.0)

    action = int(np.argmax(probs))
    confidence = float(probs[action])
    reward = estimate_reward(state, action)
    expected_savings = max(0.0, (state[6] / 100.0) * (100.0 - energy_pressure_score(state)) / 2.5)

    return {
        "action": action,
        "probs": probs,
        "confidence": confidence,
        "value": value,
        "reward": reward,
        "expected_savings": expected_savings,
    }


# ==================================================
# Penjelasan natural untuk pengguna non-teknis
# ==================================================
def build_explanation(state: np.ndarray, action: int, confidence: float) -> tuple[str, str, str, str]:
    temperature, humidity, voltage, current, power, occupancy, efficiency = state
    comfort = building_comfort_score(state)
    pressure = energy_pressure_score(state)

    if action == 0:
        headline = "Sistem memilih Mode Hemat Energi."
        reasoning = (
            f"Kondisi bangunan relatif stabil dengan skor kenyamanan {comfort:.1f}. "
            f"Konsumsi daya dan tekanan energi masih terkendali, sehingga AI menekan pemakaian energi."
        )
        recommendation = "Kurangi pendinginan berlebih dan pertahankan strategi efisiensi saat okupansi rendah."
        expected_impact = "Dampak yang diharapkan: penghematan energi lebih tinggi dengan perubahan kenyamanan minimal."
    elif action == 1:
        headline = "Sistem memilih Mode Kenyamanan Seimbang."
        reasoning = (
            f"Okupansi berada di level {occupancy:.1f}%, sementara konsumsi daya tetap stabil. "
            f"AI menyeimbangkan efisiensi energi dan kenyamanan penghuni pada kondisi ini."
        )
        recommendation = "Pertahankan strategi kontrol HVAC moderat agar kenyamanan tetap stabil tanpa boros energi."
        expected_impact = "Dampak yang diharapkan: keseimbangan terbaik antara kenyamanan termal dan efisiensi energi."
    else:
        headline = "Sistem memilih Mode Kenyamanan Tinggi."
        reasoning = (
            f"Suhu ruang {temperature:.1f}°C dan okupansi {occupancy:.1f}% menunjukkan kebutuhan kenyamanan lebih tinggi. "
            f"AI merespons dengan kontrol yang lebih kuat untuk menjaga kondisi ruang tetap nyaman."
        )
        recommendation = "Naikkan ventilasi atau pendinginan secara efisien untuk menahan kenaikan suhu dan kepadatan penghuni."
        expected_impact = "Dampak yang diharapkan: kenyamanan penghuni meningkat dengan konsumsi energi yang tetap terkontrol."

    context = (
        f"Tekanan energi saat ini {pressure:.1f}/100 dan efisiensi energi {efficiency:.1f}/100. "
        f"Keyakinan model berada di {confidence:.0%}."
    )
    return headline, reasoning, recommendation, expected_impact + " " + context


# ==================================================
# Kurva pelatihan dan penghematan
# ==================================================
def simulated_training_curve(length: int = 120) -> list[float]:
    x = np.linspace(0, 1, length)
    learning_trend = -8 + 18 * (1 - np.exp(-4.8 * x))
    oscillation = 1.4 * np.sin(np.linspace(0, 10, length))
    noise = np.random.default_rng(11).normal(0, 0.7, length)
    return (learning_trend + oscillation + noise).round(2).tolist()


def simulated_savings_curve(length: int = 120) -> list[float]:
    x = np.linspace(0, 1, length)
    trend = 12 + 22 * (1 - np.exp(-3.8 * x))
    seasonal = 1.8 * np.sin(np.linspace(0, 8, length))
    noise = np.random.default_rng(21).normal(0, 0.9, length)
    return (trend + seasonal + noise).round(2).tolist()


# ==================================================
# Plotly charts
# ==================================================
def create_probability_figure(probs: np.ndarray) -> go.Figure:
    df = pd.DataFrame(
        {
            "Strategi": [ACTION_META[i]["short"] for i in range(ACTION_DIM)],
            "Probabilitas": probs * 100,
        }
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["Probabilitas"],
            y=df["Strategi"],
            orientation="h",
            marker=dict(color=["#4cc9f0", "#4895ef", "#f72585"]),
            text=[f"{value:.1f}%" for value in df["Probabilitas"]],
            textposition="outside",
            hovertemplate="%{y}<br>Probabilitas: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="Distribusi Probabilitas Strategi Energi",
        template="plotly_dark",
        height=320,
        margin=dict(l=20, r=20, t=60, b=20),
        xaxis=dict(title="Probabilitas (%)", range=[0, 100]),
        yaxis=dict(title=""),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def create_donut_figure(probs: np.ndarray) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Pie(
                labels=[ACTION_META[i]["short"] for i in range(ACTION_DIM)],
                values=probs,
                hole=0.65,
                textinfo="label+percent",
                marker=dict(colors=["#4cc9f0", "#4895ef", "#f72585"]),
            )
        ]
    )
    fig.update_layout(
        title="Matriks Keputusan AI",
        template="plotly_dark",
        height=330,
        margin=dict(l=20, r=20, t=60, b=20),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_reward_figure(reward_trace: list[float]) -> go.Figure:
    episodes = list(range(1, len(reward_trace) + 1))
    reward_series = pd.Series(reward_trace, dtype=float)
    moving_average = reward_series.rolling(window=6, min_periods=1).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=episodes, y=reward_series, mode="lines", name="Reward", line=dict(color="#4cc9f0", width=2)))
    fig.add_trace(go.Scatter(x=episodes, y=moving_average, mode="lines", name="Moving Average", line=dict(color="#f72585", width=3)))
    fig.update_layout(
        title="Tren Pembelajaran Reward",
        template="plotly_dark",
        height=330,
        margin=dict(l=20, r=20, t=60, b=20),
        xaxis_title="Episode",
        yaxis_title="Reward",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_reward_gauge(reward: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=reward,
            delta={"reference": 0.0, "increasing": {"color": "#4cc9f0"}},
            number={"font": {"size": 36}},
            gauge={
                "axis": {"range": [-10, 15]},
                "bar": {"color": "#f72585"},
                "steps": [
                    {"range": [-10, 0], "color": "#2b2d42"},
                    {"range": [0, 7], "color": "#3a506b"},
                    {"range": [7, 15], "color": "#4cc9f0"},
                ],
            },
        )
    )
    fig.update_layout(
        template="plotly_dark",
        height=280,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_confidence_gauge(confidence: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            number={"suffix": "%", "font": {"size": 34}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#4895ef"},
                "steps": [
                    {"range": [0, 35], "color": "#2b2d42"},
                    {"range": [35, 70], "color": "#4361ee"},
                    {"range": [70, 100], "color": "#4cc9f0"},
                ],
            },
        )
    )
    fig.update_layout(
        template="plotly_dark",
        height=280,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_health_gauge(comfort: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=comfort,
            number={"suffix": "/100", "font": {"size": 34}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#4cc9f0"},
                "steps": [
                    {"range": [0, 40], "color": "#f72585"},
                    {"range": [40, 70], "color": "#4361ee"},
                    {"range": [70, 100], "color": "#4cc9f0"},
                ],
            },
        )
    )
    fig.update_layout(
        template="plotly_dark",
        height=280,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_energy_efficiency_figure(history: list[float]) -> go.Figure:
    episodes = list(range(1, len(history) + 1))
    series = pd.Series(history, dtype=float)
    rolling = series.rolling(window=8, min_periods=1).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=episodes, y=series, mode="lines", name="Efisiensi Energi", line=dict(color="#4cc9f0", width=2)))
    fig.add_trace(go.Scatter(x=episodes, y=rolling, mode="lines", name="Rata-rata Bergerak", line=dict(color="#f72585", width=3)))
    fig.update_layout(
        title="Performa Optimasi Energi",
        template="plotly_dark",
        height=330,
        margin=dict(l=20, r=20, t=60, b=20),
        xaxis_title="Episode",
        yaxis_title="Skor",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ==================================================
# CSS modern dan glassmorphism
# ==================================================
def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(76, 201, 240, 0.14), transparent 22%),
                radial-gradient(circle at top right, rgba(247, 37, 133, 0.10), transparent 20%),
                linear-gradient(180deg, #06111f 0%, #0a1220 52%, #05070d 100%);
            color: #f5f7fb;
        }

        .hero-card {
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 24px;
            padding: 28px;
            background: linear-gradient(135deg, rgba(11, 19, 36, 0.96), rgba(4, 10, 20, 0.88));
            box-shadow: 0 18px 50px rgba(0, 0, 0, 0.35);
        }

        .eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 6px 12px;
            border-radius: 999px;
            background: rgba(76, 201, 240, 0.12);
            color: #8be9fd;
            font-size: 0.8rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            font-weight: 700;
        }

        .hero-card h1 {
            font-size: 2.45rem;
            margin-bottom: 0.25rem;
            line-height: 1.04;
        }

        .hero-card p {
            color: rgba(245, 247, 251, 0.78);
            font-size: 1.03rem;
            max-width: 980px;
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 10px;
            padding: 10px 14px;
            border-radius: 999px;
            border: 1px solid rgba(255, 255, 255, 0.10);
            background: rgba(8, 16, 29, 0.82);
            color: #f8fafc;
            font-size: 0.9rem;
            margin-right: 10px;
            margin-top: 10px;
        }

        .status-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background: #4ade80;
            box-shadow: 0 0 16px rgba(74, 222, 128, 0.75);
        }

        .section-title {
            margin-top: 1.8rem;
            margin-bottom: 0.25rem;
            font-size: 1.28rem;
            font-weight: 800;
            color: #f8fafc;
        }

        .section-subtitle {
            color: rgba(245, 247, 251, 0.70);
            margin-bottom: 1rem;
        }

        .glass-card {
            background: rgba(10, 16, 30, 0.78);
            border: 1px solid rgba(255, 255, 255, 0.07);
            border-radius: 20px;
            padding: 18px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.22);
            height: 100%;
        }

        .insight-box {
            background: rgba(8, 16, 29, 0.82);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 16px 18px;
            height: 100%;
        }

        .subtle-label {
            margin: 0 0 0.25rem 0;
            color: rgba(245, 247, 251, 0.70);
            font-size: 0.84rem;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            font-weight: 700;
        }

        .ai-note {
            background: linear-gradient(135deg, rgba(76, 201, 240, 0.14), rgba(247, 37, 133, 0.10));
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 18px;
            padding: 16px 18px;
            color: #f8fafc;
        }

        .divider {
            height: 1px;
            margin: 1.15rem 0 1.15rem 0;
            background: linear-gradient(90deg, transparent, rgba(76, 201, 240, 0.50), rgba(247, 37, 133, 0.50), transparent);
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }

        div[data-testid="stMetric"] {
            background: rgba(7, 14, 24, 0.82);
            border: 1px solid rgba(255, 255, 255, 0.06);
            padding: 14px;
            border-radius: 18px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==================================================
# Komponen dashboard
# ==================================================
def render_hero(agent_ready: bool) -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="eyebrow">AI Optimasi Energi Bangunan Pintar</div>
            <h1>Optimasi Energi Bangunan Pintar Berbasis Digital Twin dan A2C</h1>
            <p>
                Dashboard ini menunjukkan bagaimana agen A2C memantau kondisi lingkungan bangunan secara real-time,
                menjaga kenyamanan penghuni, dan mengoptimalkan penggunaan energi melalui simulasi digital twin.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    badge_cols = st.columns([1.05, 1, 1, 1])
    with badge_cols[0]:
        st.markdown(
            f"<div class='status-pill'><span class='status-dot'></span>Model dimuat: {'Ya' if agent_ready else 'Mode cadangan'}</div>",
            unsafe_allow_html=True,
        )
    with badge_cols[1]:
        st.markdown("<div class='status-pill'><span class='status-dot'></span>Status AI: Aktif</div>", unsafe_allow_html=True)
    with badge_cols[2]:
        st.markdown("<div class='status-pill'><span class='status-dot'></span>Digital Twin: Sinkron</div>", unsafe_allow_html=True)
    with badge_cols[3]:
        st.markdown("<div class='status-pill'><span class='status-dot'></span>Fokus: Efisiensi Energi</div>", unsafe_allow_html=True)


def render_overview() -> None:
    st.markdown('<div class="section-title">Ringkasan Proyek</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Penjelasan singkat tentang RL, A2C, dan konsep digital twin bangunan.</div>',
        unsafe_allow_html=True,
    )

    tab_rl, tab_a2c, tab_digital_twin = st.tabs(["Reinforcement Learning", "A2C", "Digital Twin Bangunan"])
    with tab_rl:
        left, right = st.columns([1.2, 1])
        with left:
            st.info(
                "Reinforcement Learning adalah metode belajar dari percobaan dan umpan balik. Agen mencoba aksi, "
                "menerima reward, lalu belajar strategi yang paling baik untuk mencapai tujuan sistem bangunan."
            )
            st.markdown(
                """
                **Cerita sederhananya:**

                Bayangkan bangunan sebagai sistem hidup yang terus berubah. Saat penghuni bertambah, suhu naik,
                atau konsumsi daya berubah, agen AI membaca kondisi tersebut lalu memilih strategi yang paling masuk akal.
                """
            )
        with right:
            st.markdown(
                """
                <div class='glass-card'>
                    <div class='subtle-label'>Apa yang dipelajari sistem</div>
                    <h4 style='margin-top:0.35rem;'>Strategi terbaik untuk efisiensi dan kenyamanan</h4>
                    <p style='color: rgba(245,247,251,0.72);'>
                        Semakin tinggi reward, semakin baik keputusan AI dalam menyeimbangkan kenyamanan penghuni
                        dan konsumsi energi bangunan.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with tab_a2c:
        left, right = st.columns(2)
        with left:
            st.success("Actor = pengambil keputusan. Critic = penilai kualitas keputusan dan kondisi saat ini.")
            st.markdown(
                """
                **Actor**

                Mengusulkan strategi kontrol energi yang paling sesuai dengan kondisi bangunan.

                **Critic**

                Mengevaluasi apakah strategi tersebut membantu sistem mencapai efisiensi yang lebih baik.
                """
            )
        with right:
            st.warning(
                "Keduanya bekerja bersama: actor memilih tindakan, critic memberikan penilaian. Inilah inti dari A2C."
            )
            st.markdown(
                """
                **Makna praktisnya:**

                Model tidak hanya menebak. Model belajar dari situasi bangunan yang dinamis dan terus memperbaiki strategi kontrolnya.
                """
            )
    with tab_digital_twin:
        st.markdown(
            """
            <div class='ai-note'>
                <strong>Digital Twin bangunan</strong> adalah representasi virtual dari kondisi nyata bangunan.
                AI memantau suhu, kelembapan, daya, okupansi, dan efisiensi energi untuk membantu pengambilan keputusan.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_building_monitoring(state: np.ndarray) -> tuple[float, float, float]:
    temperature, humidity, voltage, current, power, occupancy, efficiency = state
    comfort = building_comfort_score(state)
    pressure = energy_pressure_score(state)

    st.markdown('<div class="section-title">Pemantauan Lingkungan Bangunan</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Kondisi bangunan yang dipantau oleh agen A2C untuk optimasi energi.</div>',
        unsafe_allow_html=True,
    )

    metrics = st.columns(4)
    metric_payload = [
        ("Skor Kenyamanan", f"{comfort:.1f}/100", "Keseimbangan suhu dan okupansi"),
        ("Tekanan Energi", f"{pressure:.1f}/100", "Semakin rendah semakin baik"),
        ("Efisiensi Energi", f"{efficiency:.1f}/100", "Target optimasi utama"),
        ("Okupansi", f"{occupancy:.1f}%", "Perubahan kebutuhan ruang"),
    ]
    for column, (label, value, delta) in zip(metrics, metric_payload):
        with column:
            st.metric(label, value, delta)

    gauge_col, progress_col, summary_col = st.columns([1, 1.2, 1])
    with gauge_col:
        st.plotly_chart(create_health_gauge(comfort), use_container_width=True, key="building_health_gauge")
    with progress_col:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        for label, value in [
            ("Suhu Ruang", temperature / 40.0),
            ("Kelembapan", humidity / 100.0),
            ("Tegangan", (voltage - 200.0) / 60.0),
            ("Arus", current / 50.0),
            ("Daya", power / 2500.0),
            ("Okupansi", occupancy / 100.0),
            ("Efisiensi", efficiency / 100.0),
        ]:
            st.markdown(f"<div class='subtle-label'>{label}</div>", unsafe_allow_html=True)
            st.progress(float(np.clip(value, 0.0, 1.0)))
        st.markdown("</div>", unsafe_allow_html=True)
    with summary_col:
        st.markdown(
            f"""
            <div class='insight-box'>
                <div class='subtle-label'>Ringkasan cepat</div>
                <p style='margin-top:0.35rem; color: rgba(245,247,251,0.76);'>
                    Bangunan saat ini berada pada suhu {temperature:.1f}°C dengan kelembapan {humidity:.1f}%. 
                    AI memantau beban listrik, okupansi, dan efisiensi energi untuk menjaga performa ruangan.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return comfort, pressure, occupancy


def render_decision_panel(state: np.ndarray, inference: dict, agent_ready: bool) -> tuple[str, str, str, str]:
    action = inference["action"]
    action_info = ACTION_META[action]
    headline, reasoning, recommendation, expected_impact = build_explanation(state, action, inference["confidence"])

    st.markdown('<div class="section-title">Panel Keputusan AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">AI memilih strategi energi berdasarkan kondisi bangunan saat ini.</div>',
        unsafe_allow_html=True,
    )

    left, center, right = st.columns([1.25, 1, 1])
    with left:
        st.markdown(
            f"""
            <div class='glass-card'>
                <div class='subtle-label'>Strategi terpilih</div>
                <h2 style='margin:0.25rem 0 0.1rem 0;'>{action_info['label']}</h2>
                <p style='color: rgba(245,247,251,0.72); margin-bottom:0.4rem;'>{action_info['description']}</p>
                <div class='divider'></div>
                <p style='margin:0; color: rgba(245,247,251,0.72);'>
                    Status model: {'Checkpoint berhasil dimuat' if agent_ready else 'Menggunakan mode cadangan'}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with center:
        st.plotly_chart(create_confidence_gauge(inference["confidence"]), use_container_width=True, key="decision_confidence_gauge")
    with right:
        st.metric("Estimasi critic", f"{inference['value']:.2f}")
        st.metric("Reward langsung", f"{inference['reward']:.2f}")

    st.markdown(
        f"""
        <div class='ai-note'>
            <strong>{headline}</strong><br>
            {reasoning}<br><br>
            <strong>Ekspektasi dampak:</strong> {expected_impact}<br>
            <strong>Rekomendasi:</strong> {recommendation}
        </div>
        """,
        unsafe_allow_html=True,
    )

    return action_info["label"], headline, recommendation, expected_impact


def render_action_probability(inference: dict) -> None:
    st.markdown('<div class="section-title">Visualisasi Probabilitas Aksi</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">AI mengevaluasi beberapa strategi energi sebelum memilih yang paling optimal.</div>',
        unsafe_allow_html=True,
    )

    probabilities = pd.DataFrame(
        {
            "Strategi": [ACTION_META[i]["short"] for i in range(ACTION_DIM)],
            "Probabilitas": [f"{value * 100:.1f}%" for value in inference["probs"]],
        }
    )

    left, right = st.columns([1, 1.4])
    with left:
        st.dataframe(probabilities, hide_index=True, use_container_width=True)
    with right:
        st.plotly_chart(create_probability_figure(inference["probs"]), use_container_width=True, key="action_probability_bars")
    st.plotly_chart(create_donut_figure(inference["probs"]), use_container_width=True, key="action_probability_donut")


def render_training_section() -> None:
    st.markdown('<div class="section-title">Performa Pelatihan RL</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Tren reward dan optimasi energi menunjukkan proses pembelajaran agen dari waktu ke waktu.</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.45, 0.95])
    with left:
        st.plotly_chart(create_reward_figure(st.session_state.reward_history), use_container_width=True, key="training_reward_curve")
    with right:
        st.markdown(
            """
            <div class='glass-card'>
                <div class='subtle-label'>Narasi pembelajaran</div>
                <h4 style='margin-top:0.35rem;'>Reward naik saat strategi energi makin efisien</h4>
                <p style='color: rgba(245,247,251,0.72);'>
                    Kenaikan reward menandakan agen semakin memahami kombinasi terbaik antara kenyamanan penghuni,
                    efisiensi energi, dan kebutuhan operasional bangunan.
                </p>
                <div class='divider'></div>
                <p style='color: rgba(245,247,251,0.72); margin-bottom:0;'>Kurva ini dibuat realistis jika log pelatihan asli belum tersedia.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_explainable_insights(state: np.ndarray, recommendation: str, expected_impact: str) -> None:
    temperature, humidity, voltage, current, power, occupancy, efficiency = state
    comfort = building_comfort_score(state)
    pressure = energy_pressure_score(state)

    st.markdown('<div class="section-title">Explainable AI Insights</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Penjelasan natural agar pengguna non-teknis memahami alasan keputusan AI.</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f"""
            <div class='insight-box'>
                <div class='subtle-label'>Observasi AI</div>
                <p style='margin-top:0.35rem; color: rgba(245,247,251,0.76);'>
                    Suhu ruang {temperature:.1f}°C, okupansi {occupancy:.1f}%, dan efisiensi {efficiency:.1f}/100
                    menjadi sinyal utama untuk strategi kontrol saat ini.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class='insight-box'>
                <div class='subtle-label'>Mengapa AI memilih ini</div>
                <p style='margin-top:0.35rem; color: rgba(245,247,251,0.76);'>
                    AI menilai kondisi bangunan dengan melihat keseimbangan antara kenyamanan termal dan konsumsi daya.
                    Saat okupansi naik atau suhu meningkat, strategi kontrol juga ikut menyesuaikan.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class='insight-box'>
                <div class='subtle-label'>Rekomendasi</div>
                <p style='margin-top:0.35rem; color: rgba(245,247,251,0.76);'>{recommendation}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class='ai-note'>
            <strong>Analisis tambahan:</strong> Skor kenyamanan {comfort:.1f}/100 dan tekanan energi {pressure:.1f}/100.
            {expected_impact}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_energy_optimization(state: np.ndarray, inference: dict) -> None:
    st.markdown('<div class="section-title">Analisis Optimasi Energi</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Visualisasi dampak keputusan AI terhadap efisiensi energi dan kenyamanan bangunan.</div>',
        unsafe_allow_html=True,
    )

    comfort = building_comfort_score(state)
    efficiency = state[6]
    savings = inference["expected_savings"]

    metric_cols = st.columns(4)
    metric_data = [
        ("Efisiensi Saat Ini", f"{efficiency:.1f}/100", "Skor efisiensi bangunan"),
        ("Perkiraan Penghematan", f"{savings:.1f}%", "Estimasi dampak optimasi"),
        ("Keseimbangan Kenyamanan", f"{comfort:.1f}/100", "Kondisi kenyamanan ruang"),
        ("Reward Optimasi", f"{inference['reward']:.2f}", "Nilai umpan balik keputusan"),
    ]
    for column, (label, value, delta) in zip(metric_cols, metric_data):
        with column:
            st.metric(label, value, delta)

    left, right = st.columns([1.1, 1.1])
    with left:
        st.plotly_chart(create_health_gauge(comfort), use_container_width=True, key="energy_comfort_gauge")
    with right:
        st.plotly_chart(create_energy_efficiency_figure(st.session_state.energy_savings_history), use_container_width=True, key="energy_optimization_curve")


def render_simulation_section(agent: A2CAgent | None) -> None:
    st.markdown('<div class="section-title">Simulasi Digital Twin</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Ubah kondisi bangunan, jalankan AI, lalu lihat bagaimana reward dan penjelasannya berubah.</div>',
        unsafe_allow_html=True,
    )

    button_cols = st.columns([1, 1, 1])
    with button_cols[0]:
        st.button("Jalankan Simulasi", use_container_width=True, key="run_simulation_button", on_click=request_run_simulation)
    with button_cols[1]:
        st.button("Acak Kondisi Bangunan", use_container_width=True, key="randomize_building_button", on_click=request_randomize_state)
    with button_cols[2]:
        st.info("Langkah: kondisi berubah, AI memilih strategi, reward diperbarui, penjelasan ikut berubah.")

    st.markdown(
        f"""
        <div class='ai-note'>
            <strong>Catatan simulasi terbaru:</strong> {st.session_state.last_simulation_note}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_conclusion(action_label: str, headline: str) -> None:
    st.markdown('<div class="section-title">Kesimpulan Profesional</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Siap digunakan untuk presentasi, seminar, tesis, atau showcase portofolio.</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.25, 1])
    with left:
        st.markdown(
            f"""
            <div class='glass-card'>
                <h4 style='margin-top:0;'>Ringkasan sistem AI bangunan</h4>
                <p style='color: rgba(245,247,251,0.72);'>
                    {headline} Sistem A2C berbasis digital twin ini menunjukkan kemampuan optimasi energi adaptif
                    melalui pembelajaran dari kondisi lingkungan bangunan dan pola okupansi yang dinamis.
                </p>
                <p style='color: rgba(245,247,251,0.72); margin-bottom:0;'>
                    Nilai tambah utamanya adalah pemantauan yang jelas, keputusan yang dapat dijelaskan, dan kontrol
                    yang relevan untuk bangunan pintar modern.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.metric("Strategi aktif", action_label)
        st.metric("Dimensi state", "7 variabel bangunan")
        st.metric("Dimensi action", "3 strategi energi")


# ==================================================
# Sidebar kontrol simulasi
# ==================================================
def sync_sidebar_state() -> None:
    st.sidebar.markdown("### Kontrol Bangunan Digital Twin")
    st.sidebar.caption("Atur kondisi bangunan untuk melihat respons agen A2C secara langsung.")

    st.sidebar.button(
        "Acak Kondisi",
        use_container_width=True,
        key="randomize_building_button",
        on_click=request_randomize_state,
    )

    for idx, (label, help_text) in enumerate(STATE_LABELS):
        low, high = default_state_range(idx)
        key = STATE_KEYS[idx]
        st.sidebar.slider(label, min_value=float(low), max_value=float(high), key=key, help=help_text)


# ==================================================
# Titik masuk aplikasi
# ==================================================
def main() -> None:
    st.set_page_config(
        page_title="Dashboard Optimasi Energi Bangunan Pintar",
        page_icon="A",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    initialize_session()
    clamp_state_values()
    inject_styles()

    agent = load_agent_safe()
    agent_ready = agent is not None

    if st.session_state.simulation_action == "randomize":
        apply_simulation()
        st.session_state.last_simulation_note = "Kondisi bangunan diacak untuk simulasi baru."
        st.session_state.simulation_action = None

    sync_sidebar_state()

    state = build_state_array()
    inference = infer_decision(agent, state)
    state, inference = process_simulation_action(agent, state, inference)

    render_hero(agent_ready)

    if agent_ready:
        st.success("Checkpoint a2c_agent.pth berhasil dimuat dan siap digunakan untuk inferensi.")
    else:
        st.warning("Dashboard tetap berjalan, tetapi model menggunakan mode cadangan karena checkpoint tidak terbaca.")

    render_overview()

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    comfort, pressure, occupancy = render_building_monitoring(state)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    action_label, headline, recommendation, expected_impact = render_decision_panel(state, inference, agent_ready)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    render_action_probability(inference)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    render_training_section()

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    render_explainable_insights(state, recommendation, expected_impact)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    render_energy_optimization(state, inference)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    render_simulation_section(agent)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    render_conclusion(action_label, headline)

    st.caption(
        f"Ringkasan kondisi saat ini: kenyamanan {comfort:.1f}/100, tekanan energi {pressure:.1f}/100, okupansi {occupancy:.1f}%."
    )


if __name__ == "__main__":
    main()
