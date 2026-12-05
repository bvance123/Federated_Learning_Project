import torch
from fl.client import local_update, predict
from fl.model import Model, get_weights
from fl.server import aggregate
from fl.convergence import bce_loss

import os
import torch

from fl.data import load_center
from fl.client import local_update, predict
from fl.model import Model, get_weights
from fl.server import aggregate
from fl.baselines import run_local_only
from fl.convergence import bce_loss
from eval.metrics import evaluate, append_rows

NAMES = {0: "Cleveland", 1: "Hungary", 2: "Switzerland", 3: "Long Beach VA"}

#Shared and grid values of mu
MU_VALUES = [0.01, 0.1, 1.0, 10.0]

SEEDS = list(range(30))
N_ROUNDS = 10
EPOCHS = 5
RESULTS_PATH = "results/sweep_metrics.csv"


def run_sweep(clients, mu_values, n_rounds, epochs):
    # FedAvg runs once. One personal model per hospital per mu value is
    # trained alongside it. Personal models never feed back into the global model.

    global_w = get_weights(Model())

    # v_by_mu[mu][hospital name] = that hospital's personal weights for that mu
    v_by_mu = {}
    for mu in mu_values:
        v_by_mu[mu] = {}
        for client in clients:
            name = client["name"]
            copy_of_global = {}
            for k, t in global_w.items():
                copy_of_global[k] = t.clone()
            v_by_mu[mu][name] = copy_of_global

    for r in range(n_rounds):
        updates = []
        counts = []

        # FedAvg step, no leash
        for client in clients:
            w = local_update(Model(), global_w, client["train"], mu=0, epochs=epochs)
            updates.append(w)
            counts.append(len(client["train"][1]))
        global_w = aggregate(updates, counts)

        # Personal models, one per mu value, one per hospital (sweep over mu values)
        for mu in mu_values:
            for client in clients:
                name = client["name"]
                v_by_mu[mu][name] = local_update(Model(), global_w, client["train"],
                                                 mu=mu, epochs=epochs,
                                                 init_weights=v_by_mu[mu][name])

    return global_w, v_by_mu


def pick_grid_mu(clients, v_by_mu, mu_values):
    # For each hospital, pick the mu with the lowest VALIDATION log loss
    best_mu = {}
    for client in clients:
        name = client["name"]
        X_val, y_val = client["val"]
        best_loss = None
        for mu in mu_values:
            loss = bce_loss(v_by_mu[mu][name], X_val, y_val)
            if best_loss is None or loss < best_loss:
                best_loss = loss
                best_mu[name] = mu
    return best_mu


def score_rows(method, weights_by_name, data, seed, mu_by_name=None):
    # Score one method on each hospital's TEST set
    rows = []
    for center in [0, 1, 2, 3]:
        name = NAMES[center]
        X_test, y_test = data[center]["test"]
        probs = predict(weights_by_name[name], X_test)
        if mu_by_name is None:
            row = evaluate(method, center, seed, y_test, probs)
        else:
            row = evaluate(method, center, seed, y_test, probs, mu=mu_by_name[name])
        rows.append(row)
    return rows


if __name__ == "__main__":

    os.makedirs("results", exist_ok=True)
    if os.path.exists(RESULTS_PATH):
        os.remove(RESULTS_PATH)

    for seed in SEEDS:
        torch.manual_seed(seed)

        # Load the data for every hospital
        data = {}
        clients = []
        for center in [0, 1, 2, 3]:
            train, val, test = load_center(center, seed=seed)
            data[center] = {"train": train, "val": val, "test": test}
            clients.append({"name": NAMES[center], "train": train, "val": val})

        # Local-only baseline (JJ's code)
        local_models = run_local_only(data, seed=seed)
        local_weights = {}
        for center in [0, 1, 2, 3]:
            local_weights[NAMES[center]] = get_weights(local_models[center])

        # FedAvg plus all personal models
        global_w, v_by_mu = run_sweep(clients, MU_VALUES, N_ROUNDS, EPOCHS)

        # FedAvg: every hospital uses the same global weights
        fed_weights = {}
        for client in clients:
            fed_weights[client["name"]] = global_w

        # Grid: each hospital's best mu, chosen on validation data
        best_mu = pick_grid_mu(clients, v_by_mu, MU_VALUES)
        grid_weights = {}
        for client in clients:
            name = client["name"]
            grid_weights[name] = v_by_mu[best_mu[name]][name]

        # Write one block of rows per method
        append_rows(score_rows("local_only", local_weights, data, seed), RESULTS_PATH)
        append_rows(score_rows("fedavg", fed_weights, data, seed), RESULTS_PATH)

        for mu in MU_VALUES:
            mu_by_name = {}
            for client in clients:
                mu_by_name[client["name"]] = mu
            append_rows(score_rows("shared_mu_" + str(mu), v_by_mu[mu], data, seed, mu_by_name),
                        RESULTS_PATH)

        append_rows(score_rows("grid_mu", grid_weights, data, seed, best_mu), RESULTS_PATH)

        print("seed", seed, "done. grid mu:", best_mu)

