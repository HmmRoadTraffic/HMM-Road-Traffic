import sys
import os
import shutil
import numpy as np
import math
import csv
import re
import scipy.stats
import time
import argparse


# ============================
# 1. Angle between two vectors
# ============================
def angle_between(u, v):
    cos_theta = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-20)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


# ==========================
# 2. Down-sampling mechanism
# ==========================
def down_sampling(trace_file, trace_file_modif, MAX_MCS, lenmc, kappa):

    MAX_SAMPLES = MAX_MCS * (lenmc - kappa) + lenmc

    # Count the number of samples
    with open(trace_file, 'r', encoding='utf-8') as f:
        nb_samples = sum(1 for _ in f)

    sampling_freq = 1
    if nb_samples > MAX_SAMPLES:
        sampling_freq = math.ceil(float(nb_samples) / float(MAX_SAMPLES))

    # Keep one line every sampling_freq lines
    with open(trace_file, 'r', encoding='utf-8') as fin, \
         open(trace_file_modif, 'w', encoding='utf-8') as fout:

        for i, line in enumerate(fin):
            if i % sampling_freq == 0:
                fout.write(line)

    return sampling_freq

# ===============================
# 3. Computing geometric features
# ===============================
def compute_features(traces_files, raw_features_files, features_files, delta_k, statsfile, features):
    # Delete existing feature files
    for fn in features_files:
        if os.path.exists(fn):
            os.remove(fn)

    # Create the statistics file
    h = open(statsfile, "w", encoding="utf-8")
    h.write(
        "{angle_median:g},{angle_scale:g},"
        "{dist_median:g},{dist_scale:g}\n"
    )
    h.close()

    # Loop through each trace file
    for tracefile, raw_featurefile, featurefile, feature in zip(
        traces_files, raw_features_files, features_files, features
    ):
        data = np.loadtxt(tracefile, delimiter=',')

        angles = []
        dists = []

        # Compute angles and distances with a step of 'delta_k'
        for t in range(len(data) - delta_k):
            u = data[t]
            v = data[t + delta_k]

            angle = angle_between(u, v)
            dist = np.linalg.norm(u - v)

            angles.append(angle)
            dists.append(dist)

        # Convert to NumPy arrays
        angles = np.asarray(angles, dtype=float)
        dists = np.asarray(dists, dtype=float)

        # ---------------------------------------------------------
        # Robust z-score scaling + Gaussian CDF (cumulative distribution function) transformation of angles
        # ---------------------------------------------------------
        angle_median = np.median(angles)
        # MAD = Median Absolute Deviation
        angle_mad = np.median(np.abs(angles - angle_median))

        # Consistent estimate of standard deviation for a normal distribution
        angle_scale = 1.4826 * angle_mad

        if angle_scale < 1e-10:
            angle_robust_z = np.zeros_like(angles)
        else:
            angle_robust_z = (
                (angles - angle_median) / angle_scale
            )

        # ---------------------------------------------------------
        # Robust z-score scaling + Gaussian CDF transformation of distances
        # ---------------------------------------------------------
        dist_median = np.median(dists)
        # MAD = Median Absolute Deviation
        dist_mad = np.median(np.abs(dists - dist_median))

        # Consistent estimate of standard deviation for a normal distribution
        dist_scale = 1.4826 * dist_mad

        if dist_scale < 1e-10:
            dist_robust_z = np.zeros_like(dists)
        else:
            dist_robust_z = (
                (dists - dist_median) / dist_scale
            )

        # ---------------------------------------------------------
        # Bounded transformation to [0, 100]
        # ---------------------------------------------------------
        # scipy.stats.norm.cdf maps the robust z-scores to (0, 1).
        # Multiplication by 100 gives values in (0, 100).
        angle_scaled = 100.0 * scipy.stats.norm.cdf(angle_robust_z)
        dist_scaled = 100.0 * scipy.stats.norm.cdf(dist_robust_z)

        # Combine the features
        feature = np.column_stack(
            (angle_scaled, dist_scaled)
        )

        # Save the corresponding feature file
        np.savetxt(
            featurefile,
            feature,
            delimiter=',',
            fmt='%g'
        )

        # Combine the raw features
        raw_feature = np.column_stack(
            (angles, dists)
        )

        # Save the corresponding feature file
        np.savetxt(
            raw_featurefile,
            raw_feature,
            delimiter=',',
            fmt='%g'
        )

        # Save the robust statistics used for normalization
        with open(statsfile, 'a', encoding='utf-8') as f:
            f.write(
                f"{angle_median:g},{angle_scale:g},"
                f"{dist_median:g},{dist_scale:g}\n"
            )

# =========================================
# 4. Cluster index corresponding to a value
# =========================================
def interval_index(value, K):

    # Find the interval [(100*(n-1))/K, (100*n)/K) containing 'value'
    for n in range(1,K):
        if (100.0*(n-1))/K <= value < (100.0*n)/K:
            return (n-1)

    # If 'value' belongs to the interval [(100*(K-1))/K, (100*K)/K]
    return (K-1)


# ===============================================
# 5. Partitioning into K equally spaced intervals
# ===============================================
def execute_clustering(input_file, output_file, nb_states, nb_symbols):
    # Load the [angle, dist] pairs
    data = np.loadtxt(input_file, delimiter=',')
    angles = data[:, 0]
    dists  = data[:, 1]

    # Vectorization to speed up processing
    I_indices = np.array([interval_index(a, nb_states) for a in angles], dtype=int)
    J_indices = np.array([interval_index(d, nb_symbols)  for d in dists], dtype=int)

    # Combine and save the results
    result = np.column_stack((I_indices, J_indices))
    np.savetxt(output_file, result, fmt='%d', delimiter=',')


# =================================
# 6. Constructing the Markov chains
# =================================
def edit_mc_file_kappa(cluster_file, mc_file, T, kappa):

    data = np.loadtxt(cluster_file, delimiter=',', dtype=int)
    # Ensure that the data has exactly two columns
    if data.ndim == 1:
        data = data.reshape(-1, 2)

    lines = []
    step = T - kappa  
    nb_mcs = 0

    for i in range(0, len(data), step):
        # Extraction of the current MC
        block = data[i:i + T]
        if len(block) == 0:
            break

        # The last MC must have the correct size
        if len(block) != T:
            block = data[i-T+len(block):i+len(block)]

        # Saving the current MC
        line = ''.join([f"({int(x)},{int(y)})" for x, y in block])
        lines.append(line)
        nb_mcs += 1

        if i + T >= len(data):
            break
			
    # Write the results
    with open(mc_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
        f.write("\n")

    return nb_mcs

# ============
# Main program
# ============
def main():
    parser = argparse.ArgumentParser(description="Transforms Road Traffic data into Markov chains.")

    parser.add_argument("--vectors_foldername", type=str, default="./vectors_districts", help="Folder containing the district's data as vectors in CSV files.")
    parser.add_argument("--vectors_foldername_modif", type=str, default="./vectors_districts_modif", help="Folder containing the district's data as vectors in CSV files after the down-sampling.")
    parser.add_argument("--mcs_foldername", type=str, default="./markov_chains", help="Folder containing the Markov chains")
    parser.add_argument("--clusters_foldername", type=str, default="./clusters", help="Folder containing the Markov chains")
    parser.add_argument("--features_foldername", type=str, default="./features", help="Folder containing the Markov chains")
    parser.add_argument("--raw_features_foldername", type=str, default="./raw_features", help="Folder containing the Markov chains")
    parser.add_argument("--stats_foldername", type=str, default="./stats_params", help="File containing the parameters of the underlying HMMs.")

    parser.add_argument("--delta_k", type=int, default=10, help="Time-shift (default = 10).")
    parser.add_argument("--nb_states", type=int, default=4, help="Number of states of the HMMs in {2,3,..,10} (default = 4).")
    parser.add_argument("--nb_symbols", type=int, default=10, help="Number of symbols of the HMMs in {2,3,..,20} (default = 10).")
    parser.add_argument("--max_mcs", type=int, default=1000, help="Maximum number of MArkov chains (default = 2000).")

    args = parser.parse_args()

    # Reading district names from a file
    districts_file = "./districts.txt"
    districts_names = np.loadtxt(districts_file, dtype=str, delimiter=',')
    nb_districts = districts_names.shape[0]
	
    districts = []
    for i in range(nb_districts):
        if districts_names[i] in ["district_3","district_4","district_7","district_8"]:
            districts.append(districts_names[i])
        else:
            print(f"Invalid district: {districts_names[i]}.")
            return

    nb_districts = len(districts)
    if nb_districts == 0:
        print("No district to process.")
        return
    elif nb_districts == 1:
        print("At least two districts are required.")
        return

    if ("district_3" in districts) or ("district_7" in districts):
        features = ["flow"]
    else:
        features = ["flow", "occupancy", "speed"]

    #=========================================================
    #          Creation of directories and subdirectories
    #=========================================================

    # Create the modified vectors directory
    vectors_foldername_modif = args.vectors_foldername_modif
    folder_path = os.path.join(os.getcwd(), vectors_foldername_modif)
    # Delete the directory and all its contents if it already exists
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    # Create the directory
    os.makedirs(folder_path)

    # Create the Markov chains directory
    mcs_foldername = args.mcs_foldername
    folder_path = os.path.join(os.getcwd(), mcs_foldername)
    # Delete the directory and all its contents if it already exists
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    # Create the directory
    os.makedirs(folder_path)


    # Create the clusters directory
    clusters_foldername = args.clusters_foldername
    folder_path = os.path.join(os.getcwd(), clusters_foldername)
    # Delete the directory and all its contents if it already exists
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    # Create the directory
    os.makedirs(folder_path)


    # Create the directory for raw geometric features
    raw_features_foldername = args.raw_features_foldername
    folder_path = os.path.join(os.getcwd(), raw_features_foldername)
    # Delete the directory and all its contents if it already exists
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    # Create the directory
    os.makedirs(folder_path)

    # Create the directory for normalized geometric features
    features_foldername = args.features_foldername
    folder_path = os.path.join(os.getcwd(), features_foldername)
    # Delete the directory and all its contents if it already exists
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    # Create the directory
    os.makedirs(folder_path)

    # Create the directory for HMM parameters
    stats_foldername = args.stats_foldername
    folder_path = os.path.join(os.getcwd(), stats_foldername)
    # Delete the directory and all its contents if it already exists
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    # Create the directory
    os.makedirs(folder_path)

    for district in districts:
	
        # Create the subdirectory for modified vectors
        foldername = vectors_foldername_modif + "/vectors_" + district
        folder_path = os.path.join(os.getcwd(), foldername)
        # Delete the directory and all its contents if it already exists
        if os.path.exists(folder_path):
            shutil.rmtree(folder_path)
        # Create the directory
        os.makedirs(folder_path)
	
        # Create the subdirectory for Markov chains
        foldername = mcs_foldername + "/mcs_" + district
        folder_path = os.path.join(os.getcwd(), foldername)
        # Delete the directory and all its contents if it already exists
        if os.path.exists(folder_path):
            shutil.rmtree(folder_path)
        # Create the directory
        os.makedirs(folder_path)
	
        # Create the subdirectory for clusters
        foldername = clusters_foldername + "/clusters_" + district
        folder_path = os.path.join(os.getcwd(), foldername)
        # Delete the directory if it already exists, along with all its contents
        if os.path.exists(folder_path):
            shutil.rmtree(folder_path)
        # Create the directory
        os.makedirs(folder_path)
	
        # Create the subdirectory for raw geometric features
        foldername = raw_features_foldername + "/raw_features_" + district
        folder_path = os.path.join(os.getcwd(), foldername)
        # Delete the directory and all its contents if it already exists
        if os.path.exists(folder_path):
            shutil.rmtree(folder_path)
        # Create the directory
        os.makedirs(folder_path)
	
        # Create the subdirectory for normalized geometric features
        foldername = features_foldername + "/features_" + district
        folder_path = os.path.join(os.getcwd(), foldername)
        # Delete the directory and all its contents if it already exists
        if os.path.exists(folder_path):
            shutil.rmtree(folder_path)
        # Create the directory
        os.makedirs(folder_path)

    #print("=========================================================")
	
    delta_k = args.delta_k
    if delta_k < 2: 
        delta_k = 2 
    if delta_k > 20: 
        delta_k = 20 
		
    nb_states = args.nb_states
    if nb_states < 2: 
        nb_states = 2 
    if nb_states > 10: 
        nb_states = 10 
	
    nb_symbols = args.nb_symbols
    if nb_symbols < 2: 
        nb_symbols = 2 
    if nb_symbols > 20: 
        nb_symbols = 20 

    lenmc = 3 * nb_states * nb_states
    while lenmc % 10 != 0:
        lenmc += 1

    kappa = int(0.1*lenmc)
    T = lenmc

    MAX_MCS = args.max_mcs
    if MAX_MCS < 100: 
        MAX_MCS = 100 
    if MAX_MCS > 5000: 
        MAX_MCS = 5000 


    # Creating the HMMs parameters file
    hmm_parameters_file = "./hmm_params.txt" 
    h = open(hmm_parameters_file, "w", encoding="utf-8")
    h.close()

    vectors_foldername = args.vectors_foldername
	
    # Input/output file names
    for k, district in enumerate(districts):

        print(f"Processing district {district} ...\n")
        statsfile = stats_foldername + "/" + district +  "_stats.csv"

        traces_files = []
        traces_files_modif = []
        raw_features_files = []
        features_files = []
        clusters_files = []
        mcs_files = []

        for f in features:

            trace_file = vectors_foldername + "/vectors_" + district + "/" + district + "_vectors_" + f + ".csv"
            traces_files.append(trace_file)

            trace_file_modif = vectors_foldername_modif + "/vectors_" + district + "/" + district + "_vectors_" + f + ".csv"
            traces_files_modif.append(trace_file_modif)

            raw_features_file = raw_features_foldername + "/raw_features_" + district + "/" + district + "_raw_features_" + f + ".csv"
            raw_features_files.append(raw_features_file)

            features_file = features_foldername + "/features_" + district + "/" + district + "_features_" + f + ".csv"
            features_files.append(features_file)

            cluster_file = clusters_foldername + "/clusters_" + district + "/" + district + "_clusters_" + f + ".csv"
            clusters_files.append(cluster_file)

            mc_file = mcs_foldername + "/mcs_" + district + "/" + district + "_mcs_" + f + ".txt"
            mcs_files.append(mc_file)


        # Down-sampling step
        print(f"Check for down-sampling ... ", end = "")
        start = time.perf_counter() 
        for trace_file, trace_file_modif in zip(traces_files, traces_files_modif):
            sampling_freq = down_sampling(trace_file, trace_file_modif, MAX_MCS, lenmc, kappa)
			
        end = time.perf_counter()
        if sampling_freq == 1:
            print(f"Not required. Duration: {end - start:g} s")
        else:
            print(f"Realized with the frequency {sampling_freq}. Duration: {end - start:g} s")

        # Compute the sequence of geometric features of the current district
        print(f"Extracting the sequential geometric features (angles,distances) ... ", end = "")
        start = time.perf_counter()
        compute_features(traces_files_modif, raw_features_files, features_files, delta_k, statsfile, features)
        end = time.perf_counter()
        print(f"Duration: {end - start:g} s")

        # Partitioning the sequences of geometric features of the current district
        print(f"Partitioning the geometric features ... ", end = "")
        start = time.perf_counter() 
        for featurefile, clusterfile in zip(features_files, clusters_files):
            execute_clustering(featurefile, clusterfile, nb_states, nb_symbols)
        end = time.perf_counter()
        print(f"Duration: {end - start:g} s")
	
        # Construct the Markov chains of the current district
        print(f"Constructing the Markov chains ... ", end = "")
        start = time.perf_counter()
        for clusterfile, mcfile in zip(clusters_files, mcs_files):
            nb_mcs = edit_mc_file_kappa(clusterfile, mcfile, T, kappa)

        # Save the sliding-window parameters to a file
        with open(hmm_parameters_file, "a") as h:
            params = f"{district},{nb_states},{nb_symbols},{lenmc},{kappa},{nb_mcs},{sampling_freq}\n"
            h.write(params)

        end = time.perf_counter()
        print(f"{nb_mcs} Markov chains, Duration: {end - start:g} s")
        print("=========================================================")

	

if __name__ == "__main__":
    main()
