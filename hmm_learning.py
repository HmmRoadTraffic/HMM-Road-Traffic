
import sys
import re
import os
import shutil
import io
import csv
from itertools import combinations
from collections import Counter
from datetime import datetime
import numpy as np
import pandas as pd
import math
import copy
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.utils as pu
from plotly.offline import get_plotlyjs
import json
# pomegranate version 0.14.8
from pomegranate import HiddenMarkovModel, State, DiscreteDistribution
import time
import argparse


# ===================================
# 1. Readjusting the rows of a matrix
# ===================================
def readjust_rows(MAT):
    for i in range(MAT.shape[0]):
        s = MAT[i, :].sum()
        if s < 1.0:
            MAT[i, :] += (1.0 - s) / MAT.shape[1]
    return MAT


# =========================================
# 2. Readjusting the components of a vector
# =========================================
def readjust_vect(v):
    s = v.sum()
    if s < 1.0:
        v += (1.0 - s) / len(v)
    return v

# ===========================================
# 3. Construction of an initial HMM
# ===========================================
def initial_hmm(lines_mc, N, M, epsilon, minfloat):

    # Initialization of variables
    transit = np.zeros((N, N), dtype=float)
    observe = np.zeros((N, M), dtype=float)
    start = np.zeros(N, dtype=float)
	
    # sequences of symbols
    sequences = [] 

    # number of processed MCs
    L = 0	

    pair_pattern = re.compile(r'\((\d+)\s*,\s*(\d+)\)')

    for line in lines_mc:
        pairs = pair_pattern.findall(line)
        if not pairs:
            continue
        L += 1
        states = [int(s) for s, _ in pairs]
        symbols = [int(o) for _, o in pairs]
        sequences.append(symbols)

        s0 = states[0]
        start[s0] += 1

        for t in range(len(states)):
            st, sym = states[t], symbols[t]
            observe[st, sym] += 1
            if t < len(states) - 1:
                transit[st, states[t+1]] += 1

    # Initializing HMM parameters
    A = np.zeros((N, N), dtype=float)
    B = np.zeros((N, M), dtype=float)
    pi = np.zeros(N, dtype=float)

    # Calculation of HMM parameters
    transit_sum = transit.sum(axis=1)
    observe_sum = observe.sum(axis=1)

    for i in range(N):
        A[i, :] = transit[i, :] / (transit_sum[i] + epsilon)
    for j in range(N):
        B[j, :] = observe[j, :] / (observe_sum[j] + epsilon)
    pi[:] = start / (1.0 + epsilon)

    # HMM parameter readjustment
    A = readjust_rows(A)
    B = readjust_rows(B)
    pi = readjust_vect(pi)

    # Safety normalization of HMM parameters
    A = A / A.sum(axis=1, keepdims=True)
    B = B / B.sum(axis=1, keepdims=True)
    pi = pi / np.sum(pi)

    # HMM parameter thresholding for improved readability
    A_threshold = np.where(A < minfloat, 0.0, A)
    B_threshold = np.where(B < minfloat, 0.0, B)
    pi_threshold = np.where(pi < minfloat, 0.0, pi)

    return A_threshold, B_threshold, pi_threshold, sequences


# ====================================================
# 4. Construction of all the initial HMMs 
# ====================================================
def init_hmms(mc_files, nb_regimes, nb_states, nb_symbols, epsilon, minfloat):

    all_initial_hmms = []
	
    for mc_file, N, M in zip(mc_files, nb_states, nb_symbols):

        with open(mc_file, 'r', encoding='utf-8') as fh:
            mcs = [line for line in fh]

        nb_lines = len(mcs)
        mcs_per_hmm = nb_lines // nb_regimes
        r = nb_lines % nb_regimes
        mcs_of_hmms = [None] * nb_regimes
        for index_hmm in range(nb_regimes):
            if r > 0:
                mcs_of_hmms[index_hmm] = mcs_per_hmm+1
                r = r-1
            else:
                mcs_of_hmms[index_hmm] = mcs_per_hmm

        start_index = 0
        index_hmm = 0
        initial_hmms = []

        for index_hmm in range(nb_regimes):
            end_index = start_index + mcs_of_hmms[index_hmm]

            lines_mc = []
            for i in range(start_index,end_index):
                lines_mc.append(mcs[i])

            A, B, pi, sequences = initial_hmm(lines_mc, N, M, epsilon, minfloat)
            initial_hmms.append((A, B, pi, sequences))
            start_index = end_index
			
        all_initial_hmms.append(initial_hmms)
		
    return all_initial_hmms

# ====================================================
# 5. Constructing a HMM object with pomegranate 0.14.8
# ====================================================
def build_hmm_pomegranate(A, B, pi):
    # Extraction of N and M
    N = B.shape[0]
    M = B.shape[1]

    # Construction of the HMM object  
    distributions = [DiscreteDistribution({k: float(B[i, k]) for k in range(M)})
                     for i in range(N)]
    hmm = HiddenMarkovModel.from_matrix(A, distributions, pi)
    hmm.bake()

    return hmm

# ================================================================================
# 6. Extracting parameters (A, B, pi) from an HMM object using pomegranate 0.14.8
# ================================================================================
def parameters_hmm_pomegranate(hmm, minfloat):

    # 1. Preparation for extraction

    # Complete matrix including start and end states
    A_tmp = hmm.dense_transition_matrix()

    # States start and end
    start = hmm.start_index
    end = hmm.end_index

    # Indexes of the true states
    states = [i for i in range(len(A_tmp)) 
                     if i not in (start, end)]

    # 2. Extraction of A by Cartesian product 
    A = A_tmp[np.ix_(states, states)]

    # 3. Extracting B from the dictionary
    B_tmp = [s.distribution.parameters
             for s in hmm.states
             if s.distribution is not None]

    B = np.array([[row[0][k] for k in sorted(row[0])]
                  for row in B_tmp], dtype=float)

    # 4. Extraction of pi
    pi = A_tmp[start, states]
		
    # 5. Thresholding for improved readability
    A_final = np.where(A < minfloat, 0.0, A)
    B_final = np.where(B < minfloat, 0.0, B)
    pi_final = np.where(pi < minfloat, 0.0, pi)

    return A_final, B_final, pi_final
	
# ==================================================
# 7. Training an HMM object with pomegranate 0.14.8
# ==================================================
def train_hmm_pomegranate(hmm_init, sequences, maxiter, minfloat):
    # 1. Baum-Welch algorithm
    hmm_final = hmm_init.fit(sequences, algorithm='baum-welch', max_iterations=maxiter, verbose=False)
    hmm_final.bake()

    # 2. Extracting the final parameters
    A_bar, B_bar, pi_bar = parameters_hmm_pomegranate(hmm_final, minfloat)

    return A_bar, B_bar, pi_bar
		
# ================================
# 8. Vector associated with a HMM
# ================================
def vector_hmm(A, B, minfloat, r, tolerance):

    # 1. Calculating the stationary distribution

    # Calculating A^(r)  
    A_power = np.copy(A)
    for i in range(1, r):
        A_next = A_power @ A
        if np.allclose(A_next, A_power, atol=tolerance):
            break
        A_power = A_next

    # here, phi = first line of A^(r)
    phi_tmp = A_power[0, :]
	# safety normalization
    phi_tmp = phi_tmp / np.sum(phi_tmp)  
    # Thresholding for improved readability
    phi = np.where(phi_tmp < minfloat, 0.0, phi_tmp)

    # 2. Calculation of the vector phi_bar
    phi_bar_tmp = phi @ B
    # Thresholding for improved readability
    phi_bar = np.where(phi_bar_tmp < minfloat, 0.0, phi_bar_tmp)

    return phi, phi_bar
		
# ==========================================
# 9. Saving a HMM in a text file
# ==========================================
def save_hmm(index_hmm, feature, A, B, pi, phi, phi_bar, file_hmms):
    separator = "========================================================"
    separator_hmm = "########################################################"

    with open(file_hmms, "a") as f:

        # 1. Index HMM
        f.write(separator_hmm + "\n")
        f.write("                         " + feature + "[HMM_" + str(index_hmm) +  "]\n")
        f.write(separator_hmm + "\n")

        # 2. Matrix A
        f.write("A:\n")
        for line in A:
            values = ",".join("%g" % val for val in line)
            f.write(values + "\n")
        f.write(separator + "\n")

        # 3. Matrix B
        f.write("B:\n")
        for line in B:
            values = ",".join("%g" % val for val in line)
            f.write(values + "\n")
        f.write(separator + "\n")

        # 4. Vector pi
        f.write("pi:\n")
        values = ",".join("%g" % val for val in pi)
        f.write(values + "\n")
        f.write(separator + "\n")

        # 5. Stationary state distribution
        f.write("phi:\n")
        np.savetxt(f, phi.reshape(1, -1), delimiter=',', fmt="%g")
        f.write(separator + "\n")

        # 6. Stationary symbol distribution
        f.write("phi_bar:\n")
        np.savetxt(f, phi_bar.reshape(1, -1), delimiter=',', fmt="%g")
        f.write("\n")

	
# ===========================
# 10. Jensen–Shannon divergence
# ===========================
def jensen_shannon_divergence(u, v):
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)

    m = 0.5 * (u + v)

    def kl_divergence(p, q):
        mask = p > 0
        return np.sum(p[mask] * np.log(p[mask] / q[mask]))

    return 0.5 * kl_divergence(u, m) + 0.5 * kl_divergence(v, m)

	
# ===========================
# 10. HMM training
# ===========================
def train_hmms(all_initial_hmms, treated_features, maxiter, minfloat, r, tolerance, final_hmm_files, csv_omega_bar, csv_omega):
    
    features = []

    # Maximum value of the Jensen–Shannon divergence
    # between two probability distributions
    MIN_JSD = np.log(2)

    for initial_hmms, treated_feature, file_hmms in zip(all_initial_hmms, treated_features, final_hmm_files):  

        distances_phi = []
        distances_phi_bar = []
		
        for index_hmm, initial_hmm in enumerate(initial_hmms):  
            (A_init, B_init, pi_init, sequence) = initial_hmm  

            hmm_init = build_hmm_pomegranate(A_init, B_init, pi_init)
            A, B, pi = train_hmm_pomegranate(hmm_init, sequence, maxiter, minfloat)
            phi, phi_bar = vector_hmm(A, B, minfloat, r, tolerance)

            if index_hmm != 0:
                # Normalized Jensen–Shannon divergence between the past and the current phi
                distance_phi = jensen_shannon_divergence(phi, old_phi) / MIN_JSD
                distances_phi.append(distance_phi)
                # Normalized Jensen–Shannon divergence between the past and the current phi_bar
                distance_phi_bar = jensen_shannon_divergence(phi_bar, old_phi_bar) / MIN_JSD
                distances_phi_bar.append(distance_phi_bar)

            save_hmm(index_hmm+1, treated_feature, A, B, pi, phi, phi_bar, file_hmms)
            old_phi = np.copy(phi)
            old_phi_bar = np.copy(phi_bar)

        omega = np.array(distances_phi, dtype=float)
        omega_bar = np.array(distances_phi_bar, dtype=float)
        features.append((omega, omega_bar))

    # Saving the curves of omega and omega_bar in files
    with open(csv_omega_bar, "w", encoding="utf-8") as f, \
         open(csv_omega, "w", encoding="utf-8") as g:
		
        for (omega, omega_bar), treated_feature in zip(features, treated_features):  
            values = ",".join("%g" % dist for dist in omega_bar)
            f.write(treated_feature + "," + values + "\n")
		
            values = ",".join("%g" % dist for dist in omega)
            g.write(treated_feature + "," + values + "\n")

    return features

# ==========================================
# 11. Partial instability rate of a customer 
# ==========================================
def partial_instability_rate(omega_bar, omega):

    auc_omega_bar = np.sum((omega_bar[:-1] + omega_bar[1:]) / 2.0)
    norm_auc_omega_bar = auc_omega_bar / (len(omega_bar)-1)

    auc_omega = np.sum((omega[:-1] + omega[1:]) / 2.0)
    norm_auc_omega = auc_omega / (len(omega)-1)

    gamma_bar = norm_auc_omega_bar
    gamma = norm_auc_omega

    return gamma_bar, gamma	

# ===========================================
# 12.Instability rate and level of a customer 
# ===========================================
def instability_rate_and_level(omega_bar, omega, coefficients_dict):

    omega_bar = np.asarray(omega_bar, dtype=float)
    omega = np.asarray(omega, dtype=float)

    # Analysis of the two halves of omega_bar and omega
    T = len(omega_bar) // 2
    # All except the last (T+1) elements (past behavior)
    omega_bar_past = omega_bar[:-(T+1)]	
    omega_past = omega[:-(T+1)]	
    # Only the last (T+1) elements (recent behavior)
    omega_bar_recent = omega_bar[-(T+1):]	
    omega_recent = omega[-(T+1):]

    # Calculation of the instability rates for past and recent behaviors
    gamma_bar_past, gamma_past = partial_instability_rate(omega_bar_past, omega_past)
    gamma_bar_recent, gamma_recent = partial_instability_rate(omega_bar_recent, omega_recent)

    # partial instability rates
    beta = coefficients_dict["beta"]
    gamma_bar = beta * gamma_bar_recent + (1.0 - beta) * gamma_bar_past
    gamma = beta * gamma_recent + (1.0 - beta) * gamma_past

    return gamma, gamma_bar 	

# ====================================================
# 13.Instability rates and levels of all the customers 
# ====================================================
def instability_rate_and_level_all(features, file_instability, treated_features, coefficients_dict):

    angles_distances_instability = []
    
    sigma = 0.0
    sigma_bar = 0.0
    sum_coefs = 1e-20

    for tf, (omega, omega_bar) in zip(treated_features, features): 
        gamma, gamma_bar = instability_rate_and_level(omega_bar, omega, coefficients_dict)
        angles_distances_instability.append((gamma, gamma_bar))
	
        sigma += coefficients_dict[tf]*gamma
        sigma_bar += coefficients_dict[tf]*gamma_bar
        sum_coefs += coefficients_dict[tf]
		
    sigma /= sum_coefs
    sigma_bar /= sum_coefs

    theta = coefficients_dict["alpha"] * sigma + (1.0 - coefficients_dict["alpha"]) * sigma_bar
    global_instability =(sigma, sigma_bar, theta)

    with open(file_instability, "w") as f:
        f.write("feature,gamma,gamma_bar\n")
        for (gamma, gamma_bar), treated_feature in zip(angles_distances_instability, treated_features): 
            f.write(treated_feature + ",")
            f.write(f"{100.0*gamma:g},")
            f.write(f"{100.0*gamma_bar:g}\n")

    return angles_distances_instability, global_instability


# =========================================================
# 14. Static PDF visualization of profile in R^2
# =========================================================
def visualize_profile_pdf(angles_distances_instability, features, mc_size, overlap, mcs_per_hmm, pdf_file, treated_features):

    # Editing the PDF file
    with PdfPages(pdf_file) as pdf:

        for treated_feature, (omega, omega_bar), (gamma, gamma_bar), size_mc, ol in zip(treated_features, features, angles_distances_instability, mc_size, overlap,):

            omega_norm = 100 * omega
            omega_bar_norm = 100 * omega_bar

            time_max = len(omega_norm)+1
            t = np.arange(1, time_max)

            fig, ax = plt.subplots(figsize=(8, 5))

            # Fixing the limits
            ax.set_xlim(0, time_max)
            ax.set_ylim(0, 100)

            # Legend
            ax.set_xlabel("Regime (r)")
            ax.set_ylabel("Instability (in %)")

            # Curve omega_bar(t): blue, thick solid line
            ax.plot(
                t, omega_bar_norm,
                color="blue",
                linewidth=2.5,
                linestyle="-",
                label="Magnitude" 
            )

            # Curve omega(t): red, thick dashed line
            ax.plot(
                t, omega_norm,
                color="red",
                linewidth=2.5,
                linestyle="--",
                label="Direction"
            )

            # Grid
            ax.grid(True)

            # Legend above
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, 1.15),
                ncol=2
            )

            # Reserve space below
            plt.tight_layout(rect=[0, 0.05, 1, 0.95])

            # instability level
            msg = f"[{treated_feature}]"

            fig.text(
                0.5, 0.03,   
                msg,
                ha="center",
                fontsize=12
            )

            # Batches per mc and overlap
            msg = f"Size of MC: {size_mc}\nOverlap: {ol}\nMCs per HMM: {mcs_per_hmm}\n"

            fig.text(
                0.97, 0.025,
                msg,
                ha="right",
                fontsize=8,
                color="gray"
            )
            
            # gamma_bar, gamma
            msg  = f"Magnitude instability: {gamma_bar*100.0:.2f}%\n"
            msg += f"Direction instability: {gamma*100.0:.2f}%\n"

            fig.text(
                0.05, 0.025,
                msg,
                ha="left",
                fontsize=8,
                color="gray"
            )

            pdf.savefig(fig)
            plt.close(fig)
			

# ===========================================================
# 15. Dynamic HTML visualization of profile in R^2
# ===========================================================
def visualize_profile_html(angles_distances_instability, features, mc_size, overlap, mcs_per_hmm, file_html, treated_features):

    data_air_quality = []

    # Prepare the data used by the HTML page
    for i, (treated_feature, (omega, omega_bar), (gamma, gamma_bar)) in enumerate(zip(treated_features, features, angles_distances_instability)):
        omega_norm = (100 * omega).tolist()
        omega_bar_norm = (100 * omega_bar).tolist()
        t = list(range(1, len(omega_norm) + 1))

        data_air_quality.append({
            "feature": treated_feature,
            "gamma_bar": float(gamma_bar * 100),
            "gamma": float(gamma * 100),
            "mc_size": int(mc_size[i]),
            "overlap": int(overlap[i]),
            "mcs_per_hmm": int(mcs_per_hmm),
            "t": list(map(int, t)),
            "omega": list(map(float, omega_norm)),
            "omega_bar": list(map(float, omega_bar_norm))
        })

    html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<script>{get_plotlyjs()}</script>

<style>
body {{
    font-family: Arial;
    margin: 0;
    padding: 0;
}}

#container {{
    width: 900px;
    margin: auto;
    position: relative;
}}

#top-bar {{
    position: relative;
    width: 100%;
    height: 58px;
}}

#fixed-legend {{
    position: absolute;
    top: 27px;
    left: 50%;
    transform: translateX(-50%);
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 25px;
    font-size: 13px;
    z-index: 30;
    white-space: nowrap;
}}

.legend-item {{
    display: flex;
    align-items: center;
    gap: 7px;
    white-space: nowrap;
    cursor: pointer;
    user-select: none;
}}

.legend-line {{
    width: 30px;
    height: 3px;
    display: inline-block;
}}

.legend-dist {{
    background: blue;
}}

.legend-angles {{
    height: 0;
    border-top: 3px dashed red;
}}

#zoom-container {{
    position: absolute;
    top: 10px;
    right: 20px;
    width: 175px;
    text-align: center;
    z-index: 30;
}}

#zoom-label {{
    font-size: 11px;
    color: #555;
    margin-bottom: 2px;
}}

#zoom-row {{
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 5px;
}}

.zoom-sign {{
    font-size: 16px;
    font-weight: bold;
    color: #555;
    width: 12px;
}}

#zoom-slider {{
    width: 135px;
    cursor: pointer;
}}

#zoom-value {{
    font-size: 10px;
    color: gray;
    margin-top: 1px;
}}

#plot-scroll {{
    width: 100%;
    overflow-x: auto;
    overflow-y: hidden;
}}

#plot-wrapper {{
    width: 900px;
    min-width: 900px;
}}

#plot {{
    width: 100%;
    height: 500px;
}}

#x-axis-title {{
    width: 100%;
    height: 25px;
    text-align: center;
    font-size: 13px;
    padding-top: 3px;
    box-sizing: border-box;
}}

#information {{
    width: 100%;
    min-height: 72px;
    position: relative;
    font-size: 10px;
    color: gray;
}}

#feature-info {{
    position: absolute;
    left: 50%;
    transform: translateX(-50%);
    top: 2px;
    text-align: center;
    white-space: nowrap;
    color: black;
    font-size: 13px;
}}

#window-info {{
    position: absolute;
    right: 0;
    top: 2px;
    text-align: right;
    line-height: 15px;
}}

#instability-info {{
    position: absolute;
    left: 0;
    top: 2px;
    text-align: left;
    line-height: 15px;
}}

#navigation {{
    width: 100%;
    height: 60px;
    position: relative;
}}

.nav-btn {{
    position: absolute;
    top: 8px;
    font-size: 28px;
    background: lightgray;
    border: none;
    cursor: pointer;
    padding: 5px 10px;
    z-index: 20;
}}

.nav-btn:disabled {{
    opacity: 0.3;
    cursor: not-allowed;
}}

#first {{
    left: -40px;
}}

#prev {{
    left: 20px;
}}

#next {{
    right: 20px;
}}

#last {{
    right: -40px;
}}
</style>
</head>

<body>
<div id="container">

    <div id="top-bar">
        <div id="fixed-legend">

            <div class="legend-item" id="legend-dist"
                 title="Click to hide/show magnitudes">
                <span class="legend-line legend-dist"></span>
                <span>Magnitude</span>
            </div>

            <div class="legend-item" id="legend-angles"
                 title="Click to hide/show directions">
                <span class="legend-line legend-angles"></span>
                <span>Direction</span>
            </div>

        </div>

        <div id="zoom-container">
            <div id="zoom-label">zoom</div>

            <div id="zoom-row">
                <span class="zoom-sign">−</span>
                <input
                    id="zoom-slider"
                    type="range"
                    min="1"
                    max="5"
                    step="0.25"
                    value="1"
                >
                <span class="zoom-sign">+</span>
            </div>

            <div id="zoom-value">1.00×</div>
        </div>
    </div>

    <div id="plot-scroll">
        <div id="plot-wrapper">
            <div id="plot"></div>
        </div>
    </div>

    <div id="x-axis-title">
        Regime (r)
    </div>

    <div id="information">
        <div id="feature-info"></div>
        <div id="window-info"></div>
        <div id="instability-info"></div>
    </div>

    <div id="navigation">
        <button id="first" class="nav-btn">⏮</button>
        <button id="prev" class="nav-btn">◀</button>
        <button id="next" class="nav-btn">▶</button>
        <button id="last" class="nav-btn">⏭</button>
    </div>

</div>

<script>
let data_air_quality = {json.dumps(data_air_quality, ensure_ascii=False)};
let index = 0;
let zoom_factor = 1.0;

// Visibility states are preserved during navigation
let dist_visible = true;
let angles_visible = true;

function update_buttons() {{
    document.getElementById("prev").disabled = (index === 0);
    document.getElementById("first").disabled = (index === 0);

    document.getElementById("next").disabled =
        (index === data_air_quality.length - 1);

    document.getElementById("last").disabled =
        (index === data_air_quality.length - 1);
}}

function update_information(c) {{
    document.getElementById("feature-info").innerHTML =
        "[<b>" + c.feature + "</b>]";

    document.getElementById("window-info").innerHTML =
        "Size of MC: " + c.mc_size + "<br>" +
        "Overlap: " + c.overlap + "<br>" +
        "MCs per HMM: " + c.mcs_per_hmm;

    document.getElementById("instability-info").innerHTML =
        "Magnitude instability: " +
        c.gamma_bar.toFixed(2) + "%<br>" +
        "Direction instability: " +
        c.gamma.toFixed(2) + "%<br>";
}}

function update_legend() {{
    document.getElementById("legend-dist").style.opacity =
        dist_visible ? "1" : "0.4";

    document.getElementById("legend-angles").style.opacity =
        angles_visible ? "1" : "0.4";
}}

function update_zoom() {{
    const base_width = 900;
    const new_width = Math.round(base_width * zoom_factor);

    const plot_wrapper =
        document.getElementById("plot-wrapper");

    plot_wrapper.style.width = new_width + "px";
    plot_wrapper.style.minWidth = new_width + "px";

    document.getElementById("zoom-value").textContent =
        zoom_factor.toFixed(2) + "×";

    if (document.getElementById("plot").data) {{
        Plotly.relayout("plot", {{
            width: new_width
        }});
    }}
}}

function display_mlp(i) {{
    index = i;

    let c = data_air_quality[index];

    let trace_dist = {{
        x: c.t,
        y: c.omega_bar,
        mode: "lines",
        name: "Magnitude",
        line: {{
            color: "blue",
            width: 3
        }},
        showlegend: false,
        visible: dist_visible
    }};

    let trace_angles = {{
        x: c.t,
        y: c.omega,
        mode: "lines",
        name: "Direction",
        line: {{
            color: "red",
            width: 3,
            dash: "dash"
        }},
        showlegend: false,
        visible: angles_visible
    }};

    const graph_width =
        Math.round(900 * zoom_factor);

    let layout = {{
        width: graph_width,
        height: 500,

        margin: {{
            t: 20,
            b: 55,
            l: 70,
            r: 20
        }},

        xaxis: {{
            title: {{
                text: ""
            }},
            range: [
                0,
                Math.max(...c.t) + 1
            ],
            fixedrange: false
        }},

        yaxis: {{
            title: {{
                text: "Instability (in %)"
            }},
            range: [0, 100],
            fixedrange: true
        }},

        plot_bgcolor: "#eff6ff",
        showlegend: false
    }};

    let config = {{
        displayModeBar: false,
        scrollZoom: false,
        responsive: false
    }};

    Plotly.newPlot(
        "plot",
        [trace_dist, trace_angles],
        layout,
        config
    ).then(function() {{
        update_zoom();
        update_legend();
    }});

    update_information(c);
    update_buttons();
}}

// Toggle the distance curve
document.getElementById("legend-dist").onclick = function() {{
    dist_visible = !dist_visible;

    Plotly.restyle(
        "plot",
        {{ visible: dist_visible }},
        [0]
    );

    update_legend();
}};

// Toggle the angle curve
document.getElementById("legend-angles").onclick = function() {{
    angles_visible = !angles_visible;

    Plotly.restyle(
        "plot",
        {{ visible: angles_visible }},
        [1]
    );

    update_legend();
}};

// Zoom slider
document.getElementById("zoom-slider").oninput = function() {{
    zoom_factor = parseFloat(this.value);
    update_zoom();
}};

// Previous feature
document.getElementById("prev").onclick = function() {{
    if (index > 0) {{
        display_mlp(index - 1);
        document.getElementById("plot-scroll").scrollLeft = 0;
    }}
}};

// Next feature
document.getElementById("next").onclick = function() {{
    if (index < data_air_quality.length - 1) {{
        display_mlp(index + 1);
        document.getElementById("plot-scroll").scrollLeft = 0;
    }}
}};

// First feature
document.getElementById("first").onclick = function() {{
    display_mlp(0);
    document.getElementById("plot-scroll").scrollLeft = 0;
}};

// Last feature
document.getElementById("last").onclick = function() {{
    display_mlp(data_air_quality.length - 1);
    document.getElementById("plot-scroll").scrollLeft = 0;
}};

// Display the initial feature
display_mlp(index);
</script>

</body>
</html>
"""

    with open(file_html, "w", encoding="utf-8") as f:
        f.write(html)

# ==========================
# 16. DTW of two time series
# ==========================
def compute_dtw(u, v):
    n = len(u)
    m = len(v)

    if n == 0 or m == 0:
        raise ValueError("Both time series must be non-empty.")

    # Initialize the cumulative cost matrix
    D = [[math.inf] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0

    # Dynamic programming
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(u[i - 1] - v[j - 1])

            D[i][j] = cost + min(
                D[i - 1][j],      # Insertion
                D[i][j - 1],      # Deletion
                D[i - 1][j - 1]   # Match
            )

    return D[n][m]
	

# ==============================
# 17. All non-empty subsets of L
# ==============================
def get_subsets(L):
    subsets_of_L = []

    for r in range(1, len(L) + 1):
        for subset in combinations(L, r):
            subsets_of_L.append(list(subset))

    return subsets_of_L

# ============
# Main program
# ============
def main():

    # Reading the parameters to be passed to command line
    parser = argparse.ArgumentParser(description="Road Traffic Comparison using HMMs")

    parser.add_argument("--mcs_foldername", type=str, default="./markov_chains", help="Folder containing the Markov chains")
    parser.add_argument("--hmm_foldername", type=str, default="./hmms_results", help="Folder containing the HMMs derived from the  Markov chains.")
    parser.add_argument("--coefficientsfile", type=str, default="coefficients.txt", help="coefficients file.")
    parser.add_argument("--global_instabilities_file", type=str, default="global_instabilities.txt", help="File containing the global instabilities of the neural networks.")
    parser.add_argument("--distancesfile", type=str, default="distances.txt", help="Distances file.")

    parser.add_argument("--nb_regimes", type=int, default=50, help="Number of HMMs in [30,500] (default = 100).")
    parser.add_argument("--maxiter", type=int, default=100, help="Maximum number of iterations for the Baum-Welch algorithm in [100,500] (default = 100).")

    args = parser.parse_args()

    global_start = time.perf_counter()

    # Check whether the MCs directory exists
    mcs_foldername = args.mcs_foldername
    folder_path = os.path.join(os.getcwd(), mcs_foldername)
    if not os.path.exists(folder_path):
        print(f"There is no folder: {mcs_foldername}.")
        return

    # Create the HMMs directory
    hmm_foldername = args.hmm_foldername
    folder_path = os.path.join(os.getcwd(), hmm_foldername)
    # Delete the directory and all its contents if it already exists
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    # Create the directory
    os.makedirs(folder_path)

    # Create the HMM_MODELS subdirectory for HMMs
    hmm_models_foldername = hmm_foldername + "/hmm_models"
    folder_path = os.path.join(os.getcwd(), hmm_models_foldername)
    # Delete the directory and all its contents if it already exists
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    # Create the directory
    os.makedirs(folder_path)

    # Create the PDF_2D subdirectory for HMMs
    pdf_foldername = hmm_foldername + "/pdf_2d"
    folder_path = os.path.join(os.getcwd(), pdf_foldername)
    # Delete the directory and all its contents if it already exists
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    # Create the directory
    os.makedirs(folder_path)

    # Create the HTML_2D subdirectory for HMMs
    html_foldername = hmm_foldername + "/html_2d"
    folder_path = os.path.join(os.getcwd(), html_foldername)
    # Delete the directory and all its contents if it already exists
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    # Create the directory
    os.makedirs(folder_path)

    # Create the OMEGA subdirectory for HMMs
    omega_foldername = hmm_foldername + "/omega"
    folder_path = os.path.join(os.getcwd(), omega_foldername)
    # Delete the directory and all its contents if it already exists
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    # Create the directory
    os.makedirs(folder_path)

    # Create the OMEGA_BAR subdirectory for HMMs
    omega_bar_foldername = hmm_foldername + "/omega_bar"
    folder_path = os.path.join(os.getcwd(), omega_bar_foldername)
    # Delete the directory and all its contents if it already exists
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    # Create the directory
    os.makedirs(folder_path)

    # Create the GAMMA_GAMMA_BAR subdirectory for HMMs
    instability_foldername = hmm_foldername + "/gamma_gamma_bar"
    folder_path = os.path.join(os.getcwd(), instability_foldername)
    # Delete the directory and all its contents if it already exists
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    # Create the directory
    os.makedirs(folder_path)
	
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

    # All feature names
    if ("district_3" in districts) or ("district_7" in districts):
        features = ["flow"]
    else:
        features = ["flow", "occupancy", "speed"]

    for district in districts:
	
        # Create the HMMs subdirectory
        foldername = hmm_models_foldername + "/hmms_" + district
        folder_path = os.path.join(os.getcwd(), foldername)
        # Delete the directory and all its contents if it already exists
        if os.path.exists(folder_path):
            shutil.rmtree(folder_path)
        # Create the directory
        os.makedirs(folder_path)
	

    MIN_HMMs = 20
    MAX_HMMs = 200

    nb_mcs = [int(params[i][5]) for i in range(nb_districts)]
    for i, nb_mc in enumerate(nb_mcs):
        if nb_mc < MIN_HMMs:
            error_msg = f"Insufficient number of Markov chains in district {districts[i]}.\n"
            error_msg += f"The number ({nb_mc}) of the Markov chains must\n"
            error_msg += f"be at least greater or equal to ({MIN_HMMs}).\n"
            print(error_msg)
            return


    # nb_regimes between MIN_HMMs and MAX_HMMs
    nb_regimes = args.nb_regimes
    if nb_regimes < MIN_HMMs:
        error_msg = f"Low number of HMMs.\n"
        error_msg += f"The number ({nb_regimes}) of HMMs must be greater or equal to ({MIN_HMMs}).\n"
        print(error_msg)
        return

    if nb_regimes > MAX_HMMs:
        error_msg = f"Too many HMMs.\n"
        error_msg += f"The number ({nb_regimes}) of HMMs must be lower or equal to ({MAX_HMMs}).\n"
        print(error_msg)
        return

    mcs_per_hmm = []
    for i, nb_mc in enumerate(nb_mcs):
        if nb_regimes > nb_mc:
            error_msg = f"Too many HMMs for the district {districts[i]}.\n"
            error_msg += f"The number ({nb_regimes}) of HMMs must be lower or equal\n"
            error_msg += f"to the number ({nb_mc}) of of Markov chains.\n"
            print(error_msg)
            return

        mcs_per_hmm.append(nb_mc // nb_regimes)
	
    # maxiter between 100 and 500
    maxiter = args.maxiter
    if maxiter < 100:
        maxiter = 100
    elif maxiter > 500:
        maxiter = 500

    # Other parameters
    minfloat = 1e-7
    epsilon = 1.0
    r = 1000
    tolerance = 1e-12

    # Reading coefficients from a file
    coefficientsfile = args.coefficientsfile
    coefficients = np.loadtxt(coefficientsfile, dtype=str, delimiter=',')
    nb_coefficients = coefficients.shape[0]

    authorized_coefficient_names = ["alpha", "beta"] + features
    coefficients_names = [coefficients[i][0] for i in range(nb_coefficients)] 
    coefficients_values = [float(coefficients[i][1]) for i in range(nb_coefficients)] 

    for coefficient_value, coefficient_name in zip (coefficients_values, coefficients_names):
        if coefficient_name not in ["alpha", "beta"]:
            if coefficient_value <= 0.0:
                error_msg = f"Invalid coefficient value ({coefficient_value:g}) for feature ({coefficient_name}).\n"
                error_msg += f"The coefficient value must be strictly positive\n"
                print(error_msg)
                return
        else:
            if coefficient_value < 0.0 or coefficient_value > 1.0:
                error_msg = f"Invalid coefficient value ({coefficient_value:g}) for feature ({coefficient_name}).\n"
                error_msg += f"The coefficient value must belong to the interval [0,1]\n"
                print(error_msg)
                return

    coefficients_dict = {}
    for coefficient_name in coefficients_names:
        if coefficient_name in authorized_coefficient_names:
            coefficients_dict[coefficient_name] = coefficients_values[coefficients_names.index(coefficient_name)]

    if len(coefficients_dict) != len(authorized_coefficient_names):
        error_msg = f"Missing coefficient(s) in file {coefficientsfile}.\n"
        print(error_msg)
        return

    # Start of timing of the time cost
    start = time.perf_counter()
    start_step = time.perf_counter()

    # --- Construct the HMMs ---
    all_features = {}

    # Creating the global instability file
    global_instabilities_file = args.global_instabilities_file
    h = open(global_instabilities_file, "w", encoding="utf-8")
    h.write("district,sigma,sigma_bar,theta\n")
    h.close()

    for index_district, district in enumerate(districts):

        # --- Construct the HMMs for the current district ---
        print(f"{index_district+1}- HMM training for {district} ... ", end = "")
        start = time.perf_counter()

        mc_files = []
        final_hmm_files = []
        pdf_file = pdf_foldername + "/" + f"{district}" + "_2d.pdf" 
        html_file = html_foldername + "/" +  f"{district}" + "_2d.html" 
        csv_omega_bar_file = omega_bar_foldername + "/" +  f"{district}" + "_omega_bar.csv" 
        csv_omega_file = omega_foldername + "/" +  f"{district}" + "_omega.csv"
        csv_instability_file = instability_foldername + "/" +  f"{district}" + "_gamma_gamma_bar.csv" 

        nb_states = []
        nb_symbols = []
        len_mcs = []
        overlap = [] 
        div_freqs = []

        for f in features:

            mc_file = mcs_foldername + "/mcs_" + district + "/" + district + "_mcs_" + f + ".txt"
            mc_files.append(mcs_foldername + "/mcs_" + district + "/" + district + "_mcs_" + f + ".txt")

            final_hmm_file = hmm_models_foldername + "/hmms_" + district + "/" + district + "_hmms_" + f + ".txt"
            final_hmm_files.append(final_hmm_file) 
    
            # Creating the final HMMs file
            h = open(final_hmm_file, "w", encoding="utf-8")
            h.close()
	
            nb_states.append(int(params[index_district][1]))
            nb_symbols.append(int(params[index_district][2]))
            len_mcs.append(int(params[index_district][3]))
            overlap.append(int(params[index_district][4]))
            div_freqs.append(int(params[index_district][6]))
			
	
        all_initial_hmms = init_hmms(mc_files, nb_regimes, nb_states, nb_symbols, epsilon, minfloat)

        # HMM training
        geometric_features  = train_hmms(all_initial_hmms, features, maxiter, minfloat, r, tolerance, final_hmm_files, csv_omega_bar_file, csv_omega_file)
        all_features[district] = geometric_features

        # Calculating instability level
        angles_distances_instability, global_instability = instability_rate_and_level_all(geometric_features, csv_instability_file, features, coefficients_dict)
	
        # Static PDF visualization of customer profile in R^2
        visualize_profile_pdf(angles_distances_instability, geometric_features, len_mcs, overlap, mcs_per_hmm[index_district], pdf_file, features)

        # Dynamic HTML visualization of customer profile in R^2
        visualize_profile_html(angles_distances_instability, geometric_features, len_mcs, overlap, mcs_per_hmm[index_district], html_file, features)

        end = time.perf_counter()
        print(f"Duration: {end - start:g} s")

        # Saving the global instabilities in a file
        with open(global_instabilities_file, "a") as h:
            (sigma, sigma_bar, theta) = global_instability
            msg = f"{district},{100.0*sigma:.2f}%,{100.0*sigma_bar:.2f}%,{100.0*theta:.2f}%\n"	
            h.write(msg)

    # Computing the distance between each couple of district
    couples = []
    n = min(3,nb_districts)
    for i in range(n):
        for j in range(i+1,n):
            index_1 = i
            index_2 = j
            couples.append((index_1 , index_2))

    msg_dtw  = "               FORMAT:\n"
    msg_dtw  += "DTW(district_i , district_j):direction-based,magnitude-based,overall\n\n"
    alpha = coefficients_dict["alpha"]
    sub_features = get_subsets(features)
	
    for sub_tf in sub_features:

        msg_dtw += "###########################################################\n"
        msg_dtw += "    {" + ','.join(sub_tf) + "}\n"
        msg_dtw += "###########################################################\n"

        for k, (i , j) in enumerate(couples):
            features_i = all_features[districts[i]]
            features_j = all_features[districts[j]]

            distances_angles = 0.0
            distances_dists = 0.0
            final_distances = 0.0

            sum_coefs = 0.0		

            d_angles = []		
            d_dists = []		

            for tf, (omega_i , omega_bar_i), (omega_j , omega_bar_j) in zip(features, features_i, features_j):

                if tf in sub_tf:		
                    sum_coefs += coefficients_dict[tf]		

                    distance_angles = compute_dtw(100.0*omega_i, 100.0*omega_j)
                    d_angles.append(distance_angles)
                    distances_angles += coefficients_dict[tf] * distance_angles

                    distance_dists = compute_dtw(100.0*omega_bar_i, 100.0*omega_bar_j)
                    d_dists.append(distance_dists)
                    distances_dists += coefficients_dict[tf] * distance_dists

            msg_dtw += "DTW(" + districts[i] + " , " + districts[j] + "):"

            final_distance_angles = distances_angles / sum_coefs
            final_distance_dists = distances_dists / sum_coefs
            final_distances = alpha * final_distance_dists + (1.0 - alpha) * final_distance_angles

            msg_dtw += f"{final_distance_angles:g},{final_distance_dists:g},{final_distances:g}\n"
            msg_d_angles = "" + ','.join(map(str,d_angles))
            msg_d_dists = "" + ','.join(map(str,d_dists))
            msg_dtw += "d_direction: " + msg_d_angles + "\n"
            msg_dtw += "d_magnitude: " + msg_d_dists + "\n"

            if k != len(couples)-1:
                msg_dtw += "-----------------------------------------------------------\n"


    # Saving the distances in a file
    distancesfile = args.distancesfile
    with open(distancesfile, "w") as h:
        h.write(msg_dtw)
		

    global_end = time.perf_counter()
    print(f"\nOverall duration: {global_end - global_start:g} s")

if __name__ == "__main__":
    main()
