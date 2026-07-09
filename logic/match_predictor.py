import pandas as pd

def get_prediction(t1_players, t2_players, bat_stats, bowl_stats, model, model_features):
    """
    Calculates averages and formats the input vector for the prediction model.
    Called during the 'Result' step of the main application.
    """
    
    # Calculate Team 1 Averages
    t1_sr = bat_stats.reindex(t1_players)['Strike_Rate'].mean()
    t1_avg = bat_stats.reindex(t1_players)['Batting_Average'].mean()
    valid_t1_bowlers = [p for p in t1_players if p in bowl_stats.index]
    t1_econ = bowl_stats.loc[valid_t1_bowlers, 'Economy_Rate'].mean() if valid_t1_bowlers else 0
    
    # Calculate Team 2 Averages
    t2_sr = bat_stats.reindex(t2_players)['Strike_Rate'].mean()
    t2_avg = bat_stats.reindex(t2_players)['Batting_Average'].mean()
    valid_t2_bowlers = [p for p in t2_players if p in bowl_stats.index]
    t2_econ = bowl_stats.loc[valid_t2_bowlers, 'Economy_Rate'].mean() if valid_t2_bowlers else 0

    # Build the single-row dataframe exactly as the model expects
    input_data = pd.DataFrame([[t1_sr, t1_avg, t1_econ, t2_sr, t2_avg, t2_econ]], 
                              columns=['T1_Batting_SR', 'T1_Batting_AVG', 'T1_Bowling_ECON', 
                                       'T2_Batting_SR', 'T2_Batting_AVG', 'T2_Bowling_ECON'])
    
    # Align columns to match the training features (fills missing columns with 0)
    input_vector = input_data.reindex(columns=model_features, fill_value=0)
    
    # Execute the prediction
    prediction = model.predict(input_vector)[0]
    prob = model.predict_proba(input_vector).max()
    
    # Map the binary output back to readable text
    winner_name = "Team Batting First" if prediction == 1 else "Team Batting Second"
    
    return winner_name, prob