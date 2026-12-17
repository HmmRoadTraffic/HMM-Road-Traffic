:: %1 = delta_k
:: %2 = nb_states
:: %3 = nb_symbols
:: %4 = max_mcs
:: %5 = nb_regimes
:: %6 = maxiter
:: %7 = A

:: RUN THE ILLUSTRATIVE SCENARIO: run_program 10 4 10 1000 70 100 5.0 

@echo off

echo.
echo =========================================================
echo 1. Transformation of road traffic data into Markov chains
echo =========================================================
python road_traffic_mc.py --delta_k %1 --nb_states %2 --nb_symbols %3 --max_mcs %4
echo.

echo =====================================
echo 2. Road traffic comparison using HMMs
echo =====================================
python hmm_learning.py --nb_regimes %5 --maxiter %6
echo.

echo ===============
echo 3. Animation 3D
echo ===============
python animation_3d.py --A %7
echo.

