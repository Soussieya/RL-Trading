# app.py
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gymnasium import spaces
import gymnasium as gym
import time
import os
import json
from datetime import datetime

# ------------------ Environment ------------------
class FXEnv(gym.Env):
    def __init__(self, df, n_bins=10):
        super(FXEnv, self).__init__()
        self.df = df.reset_index(drop=False)
        self.n_bins = n_bins
        self.current_step = 0
        self.position = 0
        self.entry_price = 0.0
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.MultiDiscrete([n_bins, n_bins])
        self.close_bins = np.linspace(self.df['Close'].min(), self.df['Close'].max(), n_bins)
        self.sma_bins = np.linspace(self.df['SMA_5'].min(), self.df['SMA_5'].max(), n_bins)

    def discretize_state(self, close, sma):
        close_bin = np.digitize(close, self.close_bins) - 1
        sma_bin = np.digitize(sma, self.sma_bins) - 1
        close_bin = int(np.clip(close_bin, 0, self.n_bins - 1))
        sma_bin = int(np.clip(sma_bin, 0, self.n_bins - 1))
        return (close_bin, sma_bin)

    def reset(self, *, seed=None, options=None):
        self.current_step = 0
        self.position = 0
        self.entry_price = 0.0
        row = self.df.iloc[self.current_step]
        return self.discretize_state(row['Close'], row['SMA_5']), {}

    def step(self, action):
        done = False
        reward = 0.0
        row = self.df.iloc[self.current_step]
        price = float(row['Close'])

        # Open position if none
        if action == 1 and self.position == 0:
            self.position = 1
            self.entry_price = price
        elif action == 2 and self.position == 0:
            self.position = -1
            self.entry_price = price

        # Close position when taking a different action
        if self.position == 1 and action != 1:
            reward = price - self.entry_price
            self.position = 0
        elif self.position == -1 and action != 2:
            reward = self.entry_price - price
            self.position = 0

        self.current_step += 1
        if self.current_step >= len(self.df) - 1:
            done = True

        next_row = self.df.iloc[self.current_step]
        next_state = self.discretize_state(next_row['Close'], next_row['SMA_5'])
        return next_state, reward, done, {}

# ------------------ Q-learning Agent ------------------
class QLearningAgent:
    def __init__(self, n_bins, n_actions=3, alpha=0.1, gamma=0.99, epsilon=0.1):
        self.q_table = np.zeros((n_bins, n_bins, n_actions), dtype=float)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.n_actions = n_actions

    def choose_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(0, self.n_actions)
        return int(np.argmax(self.q_table[state]))

    def update(self, state, action, reward, next_state):
        best_next = np.max(self.q_table[next_state])
        self.q_table[state][action] += self.alpha * (reward + self.gamma * best_next - self.q_table[state][action])

# ------------------ Experiment persistence ------------------
EXPERIMENTS_CSV = "experiments.csv"

def load_experiments():
    if os.path.exists(EXPERIMENTS_CSV):
        try:
            return pd.read_csv(EXPERIMENTS_CSV)
        except:
            return pd.DataFrame()
    return pd.DataFrame()

def append_experiment(row: dict):
    df = load_experiments()
    row_df = pd.DataFrame([row])
    if df.empty:
        row_df.to_csv(EXPERIMENTS_CSV, index=False)
    else:
        df = pd.concat([df, row_df], ignore_index=True)
        df.to_csv(EXPERIMENTS_CSV, index=False)

# ------------------ Training runner ------------------
def run_training(df_env, n_bins, n_episodes, alpha, gamma, epsilon, epsilon_decay=False, epsilon_decay_rate=0.99):
    env = FXEnv(df_env, n_bins=n_bins)
    agent = QLearningAgent(n_bins=n_bins, alpha=alpha, gamma=gamma, epsilon=epsilon)
    rewards_per_episode = []
    start_time = time.time()
    eps_initial = epsilon
    eps_final = epsilon

    for ep in range(n_episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0.0
        while not done:
            action = agent.choose_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state)
            state = next_state
            total_reward += reward
        rewards_per_episode.append(total_reward)
        if epsilon_decay:
            agent.epsilon *= epsilon_decay_rate
            eps_final = agent.epsilon

    # Save profit chart
    os.makedirs("experiments", exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    plot_path = f"experiments/profit_{timestamp}.png"
    plt.figure(figsize=(10, 5))
    plt.plot(rewards_per_episode, label="Episode Reward", color='green')
    plt.title("Per-episode Profit", fontsize=14)
    plt.xlabel("Episode")
    plt.ylabel("Profit")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

    result = {
        "n_episodes": int(n_episodes),
        "total_reward": float(np.sum(rewards_per_episode)),
        "avg_reward": float(np.mean(rewards_per_episode)),
        "best_reward": float(np.max(rewards_per_episode)),
        "worst_reward": float(np.min(rewards_per_episode)),
        "alpha": float(alpha),
        "gamma": float(gamma),
        "epsilon_initial": float(eps_initial),
        "epsilon_final": float(eps_final),
        "epsilon_decay": bool(epsilon_decay),
        "epsilon_decay_rate": float(epsilon_decay_rate) if epsilon_decay else None,
        "training_time_sec": float(time.time() - start_time),
        "date_time": datetime.utcnow().isoformat(),
        "env_name": getattr(df_env, "name", "uploaded_dataset"),
        "rewards_per_episode": json.dumps(rewards_per_episode),
        "plot_path": plot_path
    }
    return result

# ------------------ Alerts Box ------------------
def show_alerts(best, worst, avg):
    avg_type = "success" if avg >= 0 else "warning"
    color_map = {"success": "#d4edda", "warning": "#fff3cd"}
    border_map = {"success": "#155724", "warning": "#856404"}
    
    st.markdown(f"""
    <div style="
        background-color:{color_map[avg_type]};
        border: 2px solid {border_map[avg_type]};
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 15px;
        font-weight:bold;
        font-size:16px;
    ">
        🏆 Best Episode Reward: {best} <br>
        💀 Worst Episode Reward: {worst} <br>
        {"⚠️ Average reward < 0" if avg < 0 else f"✅ Average reward: {avg}"}
    </div>
    """, unsafe_allow_html=True)

# ------------------ Streamlit UI ------------------
st.set_page_config(page_title="RL Trading Platform", layout="wide")

if "experiments_df" not in st.session_state:
    st.session_state.experiments_df = load_experiments()

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Upload & Training", "Experiments"])

# Storage for uploaded dataframe
if "uploaded_df" not in st.session_state:
    st.session_state.uploaded_df = None
if "uploaded_name" not in st.session_state:
    st.session_state.uploaded_name = None

# ------------------ Home Page ------------------
if page == "Home":
    st.markdown("""
    <div style='padding:15px; border-radius:10px;'>
    <h2 style='color:#4F8A10;'>📈 Reinforcement Learning Forex Trading</h2>
    </div>
    """, unsafe_allow_html=True)

    st.image("C:/Users/rayen/OneDrive/Desktop/eya telecom/3eme telecom/RL trading/static/background.jpg", use_container_width=True)

    with st.container():
        st.markdown("""
        <div style="padding:15px; background-color:#FEEFB3; border-radius:10px;">
        <h3 style='color:#9F6000;'>Welcome!</h3>
        This platform demonstrates how <b>Reinforcement Learning (RL)</b> can be applied to Forex trading.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div style="padding:15px; background-color:#BDE5F8; border-radius:10px;">
        <h3 style='color:#00529B;'>Forex & RL Concepts</h3>
        <ul>
            <li>💱 <b>Forex Trading:</b> Buy/Sell currencies to profit from price changes.</li>
            <li>🤖 <b>Reinforcement Learning:</b> Train an agent to maximize rewards.</li>
            <li>📊 <b>States:</b> Market features like price, SMA, trends</li>
            <li>🎯 <b>Actions:</b> Buy, Sell, Hold</li>
            <li>💵 <b>Rewards:</b> Profit/Loss from trades</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="padding:15px; background-color:#F3F3F3; border-radius:10px;">
        <h3 style='color:#333333;'>How RL Works</h3>
        <ol>
            <li>🔍 Observe market state (price, SMA, trends)</li>
            <li>➡️ Choose action (buy, sell, hold)</li>
            <li>💰 Receive reward (profit/loss)</li>
            <li>♻️ Update policy to maximize cumulative reward</li>
        </ol>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.image("C:/Users/rayen/OneDrive/Desktop/eya telecom/3eme telecom/RL trading/static/background1.png", use_container_width=True)

# ------------------ Upload & Training Page ------------------
elif page == "Upload & Training":
    st.markdown("""
    <div style='padding:15px; border-radius:10px;'>
    <h2 style='color:#4F8A10;'>Upload Dataset & Train Agent</h2>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])
    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file, header=None)
            df.columns = ['Date', 'Time', 'Open', 'High', 'Low', 'Close', 'Volume']
            df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
            df.set_index('Datetime', inplace=True)
            df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
            df['SMA_5'] = df['Close'].rolling(5).mean()
            df['SMA_20'] = df['Close'].rolling(20).mean()
            df.bfill(inplace=True)
            st.session_state.uploaded_df = df
            st.session_state.uploaded_name = uploaded_file.name
            st.success(f"Uploaded dataset: {uploaded_file.name}")
            if st.checkbox("Show preview"):
                st.dataframe(df.head(20))
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")

    if st.session_state.uploaded_df is not None:
        df = st.session_state.uploaded_df
        st.markdown(f"**Using dataset:** `{st.session_state.uploaded_name}` — rows: {len(df)}")

        with st.form("training_form"):
            st.subheader("Agent hyperparameters")
            cols = st.columns(3)
            with cols[0]:
                n_bins = st.number_input("Number of bins", 2, 50, 10)
                n_episodes = st.number_input("Episodes", 1, 1000, 20)
            with cols[1]:
                alpha = st.number_input("Alpha", 0.0, 1.0, 0.1, format="%.4f")
                gamma = st.number_input("Gamma", 0.0, 1.0, 0.99, format="%.4f")
            with cols[2]:
                epsilon = st.number_input("Epsilon", 0.0, 1.0, 0.1, format="%.4f")
                epsilon_decay = st.checkbox("Use epsilon decay")
                epsilon_decay_rate = st.number_input("Decay rate", 0.0, 1.0, 0.99, format="%.4f")

            st.markdown("---")
            run_cols = st.columns(2)
            with run_cols[0]:
                run_save_btn = st.form_submit_button("Run & Save Experiment")
            with run_cols[1]:
                run_preview_btn = st.form_submit_button("Run Preview Only")

        if run_save_btn or run_preview_btn:
            st.info("Training started...")
            result = run_training(
                df_env=df,
                n_bins=int(n_bins),
                n_episodes=int(n_episodes),
                alpha=float(alpha),
                gamma=float(gamma),
                epsilon=float(epsilon),
                epsilon_decay=epsilon_decay,
                epsilon_decay_rate=float(epsilon_decay_rate)
            )
            st.success("Training finished.")

            # ------------------ Alerts ------------------
            show_alerts(result['best_reward'], result['worst_reward'], result['avg_reward'])

            st.subheader("Current run summary")
            curr_row = {k: result[k] for k in result if k != "rewards_per_episode" and k != "plot_path"}
            st.table(pd.Series(curr_row).to_frame("value"))

            st.subheader("Per-episode rewards")
            per_ep_df = pd.DataFrame({"episode": list(range(1, len(json.loads(result["rewards_per_episode"])) + 1)),
                                      "total_reward": json.loads(result["rewards_per_episode"])})

            st.line_chart(per_ep_df.set_index("episode")["total_reward"])
            st.dataframe(per_ep_df)

            st.session_state.last_run = result
            if run_save_btn:
                append_experiment(result)
                st.session_state.experiments_df = load_experiments()
                st.success("Experiment saved.")

# ------------------ Experiments Page ------------------
elif page == "Experiments":
    st.markdown("""
    <div style='padding:15px; border-radius:10px;'>
    <h2 style='color:#4F8A10;'>Saved Experiments</h2>
    </div>
    """, unsafe_allow_html=True)

    st.session_state.experiments_df = load_experiments()
    df_exp = st.session_state.experiments_df

    if df_exp.empty:
        st.info("No experiments saved yet.")
    else:
        st.subheader("Experiments Table")
        st.dataframe(df_exp.sort_values("date_time", ascending=False).reset_index(drop=True))

        st.subheader("Inspect Experiment")
        idx = st.number_input("Experiment index (0 = first):", min_value=0, max_value=len(df_exp)-1, value=0, step=1)
        if st.button("Show experiment details"):
            row = df_exp.iloc[int(idx)]
            meta_cols = [c for c in df_exp.columns if c not in ["rewards_per_episode", "plot_path"]]
            meta = {c: row[c] for c in meta_cols}
            st.table(pd.Series(meta).to_frame("value"))

            rewards = json.loads(row["rewards_per_episode"])
            per_ep_df = pd.DataFrame({"episode": list(range(1, len(rewards)+1)), "total_reward": rewards})
            st.subheader("Per-episode rewards")
            st.line_chart(per_ep_df.set_index("episode")["total_reward"])
            st.dataframe(per_ep_df)

            # Show profit chart
            if "plot_path" in row and os.path.exists(row["plot_path"]):
                st.image(row["plot_path"], caption="Profit chart", use_container_width=True)
            else:
                st.warning("No plot available for this experiment.")

        st.write("---")
        export_col1, export_col2 = st.columns(2)
        with export_col1:
            if st.download_button("Download experiments.csv",
                                   data=open(EXPERIMENTS_CSV, "rb").read() if os.path.exists(EXPERIMENTS_CSV) else b"",
                                   file_name="experiments.csv"):
                st.success("Downloaded CSV.")
        with export_col2:
            if st.button("Clear all experiments"):
                if os.path.exists(EXPERIMENTS_CSV):
                    os.remove(EXPERIMENTS_CSV)
                st.session_state.experiments_df = load_experiments()
                st.success("All experiments cleared.")
