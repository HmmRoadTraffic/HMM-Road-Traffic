import sys
import os
import shutil
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import argparse


# =====================
# 1. Reading a CSV file 
# =====================
def read_csv_matrix(filename):
    """
    Read a CSV file containing feature names followed by numerical values.
    The first column contains the name of each time series.
    """

    if not os.path.isfile(filename):
        raise FileNotFoundError(f"File not found: {filename}")

    data = pd.read_csv(filename, header=None)

    # Extract feature names from the first column.
    feature_names = data.iloc[:, 0].astype(str).tolist()

    # Extract numerical values from the remaining columns.
    matrix = data.iloc[:, 1:].to_numpy(dtype=float)

    if matrix.ndim != 2:
        raise ValueError(f"Invalid matrix in {filename}.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            f"The file {filename} contains missing or invalid values."
        )

    return feature_names, matrix


# =========================================================
# 2. Read and validate the direction and magnitude matrices
# =========================================================
def read_input_data(direction_file, magnitude_file):

    direction_names, direction = read_csv_matrix(direction_file)
    magnitude_names, magnitude = read_csv_matrix(magnitude_file)

    if direction.shape != magnitude.shape:
        raise ValueError(
            "The two CSV files must have identical dimensions. "
            f"Direction: {direction.shape}, Magnitude: {magnitude.shape}"
        )

    if direction_names != magnitude_names:
        raise ValueError(
            "The feature names in the two CSV files must be identical."
        )

    if direction.shape[1] < 1:
        raise ValueError("The CSV files must contain at least one column.")

    return direction_names, direction, magnitude


# =================================================
# 3. Compute the 3D coordinates of all trajectories
# =================================================
def compute_trajectories(A, direction, magnitude):
    """
    x(i,t) = magnitude(i,t) * cos(direction(i,t))
    y(i,t) = magnitude(i,t) * sin(direction(i,t))
    z(i,t) = t
    """

    n_series, n_steps = direction.shape

    x = A * magnitude * np.cos(math.pi * direction)
    y = A * magnitude * np.sin(math.pi * direction)

    z = np.tile(
        np.arange(1, n_steps + 1),
        (n_series, 1)
    )

    return x, y, z


# =====================================
# 4. Create an interactive 3D animation
# =====================================
def create_animation(x, y, z, feature_names, output_file):
    """
    Each row represents an independent trajectory.
    All trajectories evolve simultaneously.
    """

    n_series, n_steps = x.shape

    colors = px.colors.qualitative.Plotly

    # Build the initial frame.
    initial_data = []

    for i in range(n_series):

        color = colors[i % len(colors)]

        # Trajectory up to the current time.
        initial_data.append(
            go.Scatter3d(
                x=[x[i, 0]],
                y=[y[i, 0]],
                z=[z[i, 0]],
                mode="lines",
                line=dict(color=color, width=5),
                name=feature_names[i],
                legendgroup=f"series_{i}",
                showlegend=True
            )
        )

        # Current position.
        initial_data.append(
            go.Scatter3d(
                x=[x[i, 0]],
                y=[y[i, 0]],
                z=[z[i, 0]],
                mode="markers",
                marker=dict(color=color, size=5),
                name=f"Position {feature_names[i]}",
                legendgroup=f"series_{i}",
                showlegend=False
            )
        )

    # Generate the animation frames.
    frames = []

    for t in range(n_steps):

        frame_data = []

        for i in range(n_series):

            color = colors[i % len(colors)]

            # Trajectory from the first observation to time t.
            frame_data.append(
                go.Scatter3d(
                    x=x[i, :t + 1],
                    y=y[i, :t + 1],
                    z=z[i, :t + 1],
                    mode="lines",
                    line=dict(color=color, width=5)
                )
            )

            # Current position at time t.
            frame_data.append(
                go.Scatter3d(
                    x=[x[i, t]],
                    y=[y[i, t]],
                    z=[z[i, t]],
                    mode="markers",
                    marker=dict(color=color, size=5)
                )
            )

        frames.append(
            go.Frame(
                data=frame_data,
                name=str(t + 1),
                traces=list(range(2 * n_series))
            )
        )

    # Animation controls.
    sliders = [
        {
            "active": 0,
            "currentvalue": {
                "prefix": "Time step: ",
                "font": {"size": 14}
            },
            "pad": {"t": 50},
            "steps": [
                {
                    "label": str(t + 1),
                    "method": "animate",
                    "args": [
                        [str(t + 1)],
                        {
                            "mode": "immediate",
                            "frame": {
                                "duration": 100,
                                "redraw": True
                            },
                            "transition": {"duration": 0}
                        }
                    ]
                }
                for t in range(n_steps)
            ]
        }
    ]

    # Build the 3D figure.
    fig = go.Figure(
        data=initial_data,
        frames=frames
    )

    fig.update_layout(
        title=dict(
            text="3D Animation of Direction-Magnitude Trajectories",
            x=0.5,
            xanchor="center",
            y=0.95
        ),

        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Time (t)",
            aspectmode="auto"
        ),

        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.05,
                "y": 1.05,
                "xanchor": "left",
                "yanchor": "top",
                "pad": {
                    "r": 20,
                    "t": 0,
                    "b": 0,
                    "l": 5
                },
                "font": {
                    "size": 22,
                    "color": "#808080",
                    "family": "Arial"
                },
                "buttons": [
                    {
                        "label": "▶",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {
                                    "duration": 300,
                                    "redraw": True
                                },
                                "transition": {"duration": 0},
                                "fromcurrent": True
                            }
                        ]
                    },
                    {
                        "label": "Ⅱ",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {
                                    "duration": 0,
                                    "redraw": False
                                },
                                "mode": "immediate",
                                "transition": {"duration": 0}
                            }
                        ]
                    },
                    {
                        "label": "■",
                        "method": "animate",
                        "args": [
                            ["1"],
                            {
                                "mode": "immediate",
                                "frame": {
                                    "duration": 0,
                                    "redraw": True
                                },
                                "transition": {"duration": 0}
                            }
                        ]
                    }
                ]
            }
        ],

        sliders=sliders,

        width=1100,
        height=800,

        legend=dict(
            title="Features",
            itemsizing="constant"
        )
    )

    # Save the interactive animation.
    fig.write_html(
        output_file,
        auto_open=False,
        include_plotlyjs=True
    )

    print(f"Animation successfully saved to: {output_file}")

# ============
# Main program
# ============
def main():

    # Reading the parameters to be passed to command line
    parser = argparse.ArgumentParser(description="Road traffic 3D animation")

    parser.add_argument("--A", type=float, default=5.0, help="Magnitude (default = 5.0).")

    args = parser.parse_args()
    A = args.A

    # Reading model parameters from a file
    hmm_parameters_file = "./hmm_params.txt"
    params = np.loadtxt(hmm_parameters_file, dtype=str, delimiter=',')
    nb_districts = params.shape[0]
    if nb_districts == 0:
        print("No district to process.")
        return
    elif nb_districts == 1:
        print("At least two districts are required.")
        return

    districts = [params[i][0] for i in range(nb_districts)]

    omega_dir = "./hmms_results/omega/"
    omega_bar_dir = "./hmms_results/omega_bar/"

    # Create the 3D animation folder
    animations_3d_dir = "./html_3d"
    folder_path = os.path.join(os.getcwd(), animations_3d_dir)

    # Remove the folder and all its contents if it already exists
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)

    # Create the folder
    os.makedirs(folder_path)

    for district in districts:

        direction_file = omega_dir + district + "_omega.csv"
        magnitude_file = omega_bar_dir + district + "_omega_bar.csv"
        output_file = animations_3d_dir + "/" + district + "_3d.html"

        # Read input matrices.
        feature_names, direction, magnitude = read_input_data(
            direction_file, magnitude_file
        )

        # Compute 3D coordinates.
        x, y, z = compute_trajectories(A, direction, magnitude)

        # Generate the 3D animation.
        create_animation(x, y, z, feature_names, output_file)


if __name__ == "__main__":
    main()
