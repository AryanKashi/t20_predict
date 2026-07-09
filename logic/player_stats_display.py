import streamlit as st
import pandas as pd
import plotly.express as px

def create_team_graph(team_data, title, color_sequence):
    """Helper function to build a standardized grouped bar chart for a team."""
    if team_data.empty:
        return None
        
    melted_data = team_data.reset_index().melt(
        id_vars=['Batter'], 
        value_vars=['Strike_Rate', 'Batting_Average'], 
        var_name='Stat Type', 
        value_name='Value'
    )
    
    melted_data['Stat Type'] = melted_data['Stat Type'].replace({
        'Strike_Rate': 'Strike Rate', 
        'Batting_Average': 'Batting Average'
    })

    fig_bar = px.bar(
        melted_data, 
        x='Batter', 
        y='Value', 
        color='Stat Type', 
        barmode='group', 
        text_auto='.1f', 
        color_discrete_sequence=color_sequence
    )
    
    # --- THE DYNAMIC WIDTH FIX ---
    num_players = len(team_data)
    if num_players <= 2:
        fig_bar.update_traces(width=0.25) 
        fig_bar.update_layout(bargap=0.8)
    else:
        fig_bar.update_layout(bargap=0.3)
        
    fig_bar.update_layout(
        title=title,
        title_x=0.5,
        paper_bgcolor="rgba(0,0,0,0)", 
        plot_bgcolor="rgba(0,0,0,0)", 
        font_color="#fafafa", 
        xaxis_title="", 
        yaxis_title="Stat Value",
        legend_title="",
        margin=dict(t=40, b=0, l=0, r=0),
        hovermode="x unified",
        bargroupgap=0.1 
    )
    
    # --- THE FIX: FORCED TICK ANGLE ---
    # Setting tickangle=-45 ensures both graphs tilt the names identically
    fig_bar.update_xaxes(showgrid=False, tickangle=-45)
    fig_bar.update_yaxes(showgrid=True, gridcolor='rgba(255,255,255,0.1)')
    
    return fig_bar


def show_player_stats(t1_players, t2_players, bat_stats, bowl_stats):
    st.markdown("<h3 style='text-align: center; color: #888;'>📊 Squad Batting Comparison</h3>", unsafe_allow_html=True)
    
    # Extract data for both teams
    t1_data = bat_stats.reindex(t1_players).dropna(subset=['Strike_Rate', 'Batting_Average'])
    t2_data = bat_stats.reindex(t2_players).dropna(subset=['Strike_Rate', 'Batting_Average'])
    
    if t1_data.empty and t2_data.empty:
        st.warning("No batting data available for the selected players.")
        return

    # Create side-by-side columns
    col1, col2 = st.columns(2)
    
    with col1:
        # Team 1 uses the Red theme
        fig1 = create_team_graph(t1_data, "Batting First", ['#ff4b4b', '#ff8b8b'])
        if fig1:
            st.plotly_chart(fig1, use_container_width=True)
        else:
            st.info("No valid batting data found for this squad.")
            
    with col2:
        # Team 2 uses the Red theme
        fig2 = create_team_graph(t2_data, "Batting Second", ['#ff4b4b', '#ff8b8b'])
        if fig2:
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No valid batting data found for this squad.")