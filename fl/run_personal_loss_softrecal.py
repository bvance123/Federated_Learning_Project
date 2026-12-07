import csv
import random
import sys
import torch

from fl.data import load_center
from fl.personal_loss_softrecal import run_personal
from fl.personal_loss_recal import recal_bce
from fl.client import local_update, predict
from fl.model import Model, get_weights

from eval.metrics import evaluate, append_rows
from fl.convergence import bce_loss
from fl.baselines import run_local_only
import os

RESULTS_PATH = "results/personal_loss_softrecal_metrics.csv"
HISTORY_DIR = "results/mu_history_softrecal"

#Define simulation variables
SEEDS = list(range(30))
NAMES = {0: "Cleveland", 1: "Hungary", 2: "Switzerland", 3: "Long Beach VA"}
N_ROUNDS = 30
EPOCHS = 5
K = 10.0       # steepness of the soft rule: P(double) = sigmoid(K * loss gap)
WARMUP = 20   # mu stays put for 20 rounds so the global model can mature first

# Optional: python -m fl.run_personal_loss_soft 3   runs only the first 3 seeds
if len(sys.argv) > 1:
    SEEDS = list(range(int(sys.argv[1])))


os.makedirs("results", exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)
if os.path.exists(RESULTS_PATH):
    os.remove(RESULTS_PATH)

#Iterate through different seeds so that results don't depend 
#on a singular seed
for seed in SEEDS:
    torch.manual_seed(seed)

    data = {}
    clients = []
    for center in [0, 1, 2, 3]:
        train, val, test = load_center(center, seed=seed)
        data[center] = {"train": train, "val": val, "test": test}
        clients.append({"name": NAMES[center], "train": train, "val": val})

    # local-only models, JJ's code
    #Train local hospitals without mu adjustment
    local_models = run_local_only(data, seed=seed)

    #Record the results of training without mu
    local_val_loss = {}
    for center in [0, 1, 2, 3]:
        X_val, y_val = data[center]["val"]
        local_val_loss[NAMES[center]] = recal_bce(get_weights(local_models[center]), X_val, y_val)
        

    #Train personal hospitals with the mu rule
    global_w, v, mu, history = run_personal(clients, local_val_loss, N_ROUNDS, EPOCHS, warmup=WARMUP, steepness=K, rng=random.Random(seed))

        # 4. Run each personal hospital on its own  test data and record
        #how it does after training
    rows = []
    for center in [0, 1, 2, 3]:
        name = NAMES[center]
        X_test, y_test = data[center]["test"]
        probs = predict(v[name], X_test)
        row = evaluate("personal_adaptive_softrecal", center, seed, y_test, probs, mu=mu[name])
        rows.append(row)
    append_rows(rows, RESULTS_PATH)

    #Add local results to the results file
    local_rows = []
    for center in [0, 1, 2, 3]:
        X_test, y_test = data[center]["test"]
        probs = predict(get_weights(local_models[center]), X_test)
        local_rows.append(evaluate("local_only", center, seed, y_test, probs))
    append_rows(local_rows, RESULTS_PATH)

    # 5. save the mu history
    with open(f"{HISTORY_DIR}/mu_history_softrecal_seed{seed}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)