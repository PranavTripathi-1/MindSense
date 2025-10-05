import streamlit as st
import plotly.graph_objects as go

def display_results(results):
    st.subheader("🧠 Prediction Results")
    labels = list(results.keys())
    probs = [results[k]['prob'] for k in labels]

    fig = go.Figure(data=[go.Bar(x=labels, y=probs, text=[f"{p*100:.1f}%" for p in probs],
                                 textposition="auto", marker_color=["#FFB6C1","#87CEEB","#98FB98"])])
    fig.update_layout(title="Mental Health Condition Probabilities", yaxis_title="Probability")
    st.plotly_chart(fig, use_container_width=True)
