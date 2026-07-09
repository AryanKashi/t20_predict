import streamlit as st
import pickle
import pandas as pd
import time
import plotly.express as px
import numpy as np
from logic.player_stats_display import show_player_stats
from logic.match_predictor import get_prediction

st.set_page_config(page_title="T20 Simulator", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
    <style>
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    .dashboard-title {
        text-align: center;
        font-size: 40px;
        font-weight: 800;
        text-transform: uppercase;
        color: #ff4b4b;
        margin-bottom: 0px;
    }
    .dashboard-subtitle {
        text-align: center;
        font-size: 20px;
        color: #888;
        margin-bottom: 30px;
    }
    div[data-testid="metric-container"] {
        background-color: #1a1c23;
        border: 1px solid #2e303e;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    div[data-baseweb="select"] {
        transition: all 0.2s ease-in-out;
    }
    div[data-baseweb="select"]:hover {
        border-color: #ff4b4b !important;
        box-shadow: 0 0 8px rgba(255, 75, 75, 0.4) !important;
    }
    div[data-testid="stButton"] button {
        transition: all 0.2s ease-in-out !important;
    }
    div[data-testid="stButton"] button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 15px rgba(255, 75, 75, 0.4) !important;
        border-color: #ff4b4b !important;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    df = pd.read_csv("data/ball_by_ball_it20.csv")
    bat = pd.read_csv("data/v2_batting_stats.csv").set_index('Batter')
    bowl = pd.read_csv("data/v2_bowling_stats.csv").set_index('Bowler')
    
    with open('models/player_matchup.pkl', 'rb') as f:
        my_model_data = pickle.load(f)
        
    # Returned 5 items instead of 6
    return df, bat, bowl, my_model_data['model'], my_model_data['features']

# Unpacking 5 items instead of 6
df, bat, bowl, my_model, features = load_assets()

st.sidebar.header("⚙️ Match Configuration")

venue = st.sidebar.selectbox("📍 Select Venue", sorted(df['Venue'].dropna().unique()))

available_teams = sorted(df[df['Venue'] == venue]['Bat First'].unique())

if len(available_teams) < 2:
    st.sidebar.error("Not enough team data for this venue.")
    st.stop()

team1 = st.sidebar.selectbox("Batting First", available_teams)
team2 = st.sidebar.selectbox("Batting Second", [t for t in available_teams if t != team1])

def get_players(team_name, venue_name):
    players = df[(df['Bat First'] == team_name) & (df['Venue'] == venue_name)]['Batter'].unique()
    return sorted(players)

t1_list = get_players(team1, venue)
t2_list = get_players(team2, venue)

st.sidebar.subheader("Key Players")
t1_players = st.sidebar.multiselect(f"{team1} Players", t1_list, max_selections=5)
t2_players = st.sidebar.multiselect(f"{team2} Players", t2_list, max_selections=5)

run_sim = st.sidebar.button("⚡ RUN SIMULATION", use_container_width=True, type="primary")

st.markdown(f"<div class='dashboard-title'>{team1} vs {team2}</div>", unsafe_allow_html=True)
st.markdown(f"<div class='dashboard-subtitle'>📍 {venue}</div>", unsafe_allow_html=True)

if run_sim:
    if len(t1_players) == 0 or len(t2_players) == 0:
        st.warning("⚠️ Please select at least one player for both teams in the sidebar.")
    else:
        with st.spinner('Running AI Match Simulation...'):
            time.sleep(1.5)
            
        winner, prob = get_prediction(t1_players, t2_players, bat, bowl, my_model, features)
        
        t1_prob = prob if winner == "Team Batting First" else (1 - prob)
        t2_prob = prob if winner == "Team Batting Second" else (1 - prob)
        
        st.write("---")
        
        st.subheader("🏆 Match Prediction")
        win_col1, win_col2, win_col3 = st.columns([2, 1, 2])
        
        with win_col1:
            st.metric(label=f"{team1} Win Probability", value=f"{t1_prob*100:.1f}%")
            st.progress(float(t1_prob))
            
        with win_col2:
            st.markdown("<h2 style='text-align: center; color: #888; margin-top: 20px;'>VS</h2>", unsafe_allow_html=True)
            
        with win_col3:
            st.metric(label=f"{team2} Win Probability", value=f"{t2_prob*100:.1f}%")
            st.progress(float(t2_prob))

        st.write("---")
        
        st.subheader("📈 Post-Match Analytics")
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            st.markdown("<h5 style='text-align: center; color: #888;'>Win Probability Breakdown</h5>", unsafe_allow_html=True)
            
            pie_data = pd.DataFrame({
                'Team': [team1, team2],
                'Probability': [t1_prob, t2_prob]
            })
            
            fig_pie = px.pie(
                pie_data, 
                values='Probability', 
                names='Team',
                hole=0.4, 
                color='Team',
                color_discrete_sequence=['#ff4b4b', '#1f77b4'] 
            )
            
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", 
                plot_bgcolor="rgba(0,0,0,0)", 
                font_color="#fafafa",
                margin=dict(t=20, b=20, l=20, r=20)
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with chart_col2:
            st.markdown("<h5 style='text-align: center; color: #888;'>Simulated Match Momentum</h5>", unsafe_allow_html=True)
            
            overs = list(range(1, 21))
            
            t1_base_rr = 7.5 + (t1_prob * 2)
            t2_base_rr = 7.5 + (t2_prob * 2)
            
            t1_runs = np.cumsum(np.abs(np.random.normal(loc=t1_base_rr, scale=2.5, size=20)))
            t2_runs = np.cumsum(np.abs(np.random.normal(loc=t2_base_rr, scale=2.5, size=20)))
            
            wave_data = pd.DataFrame({
                'Over': overs,
                team1: t1_runs,
                team2: t2_runs
            }).set_index('Over')
            
            st.area_chart(wave_data, color=["#ff4b4b", "#1f77b4"])

        st.write("---")
        
        show_player_stats(t1_players, t2_players, bat, bowl)
        
else:
    st.info("👈 Configure your match settings in the sidebar and click **Run Simulation** to generate the dashboard.")
    st.image("https://images.unsplash.com/photo-1540747913346-19e32dc3e97e?ixlib=rb-4.0.3&auto=format&fit=crop&w=1600&q=80", use_container_width=True)