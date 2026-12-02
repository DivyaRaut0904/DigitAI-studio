import plotly.graph_objects as go


def probability_chart(probabilities: list[float], predicted_digit: int):
    colors = ["#A3E635" if digit == predicted_digit else "#7C3AED" for digit in range(10)]
    fig = go.Figure(go.Bar(
        x=list(range(10)),
        y=[value * 100 for value in probabilities],
        marker_color=colors,
    ))
    fig.update_layout(
        template="plotly_dark",
        title="Digit Probability Scores",
        xaxis_title="Digit",
        yaxis_title="Probability (%)",
        height=390,
    )
    return fig
