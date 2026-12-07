from fl.client import local_update, predict
from fl.model import Model, get_weights
from fl.server import aggregate, drift
from fl.convergence import bce_loss
import math
import torch

def recal_bce(weights, X, y):
    # Validation log loss AFTER shifting the model's log-odds by one number b,
    # chosen so the average prediction matches the hospital's own positive rate.
    # The shift keeps the patient ordering (AUROC unchanged) and only removes
    # base-rate error, so the loss reflects ranking quality more than level.
    # If the validation set has only one class, fall back to plain log loss.
    if float(y.min()) == float(y.max()):
        return bce_loss(weights, X, y)

    p = predict(weights, X).clamp(1e-6, 1 - 1e-6)
    logit = torch.log(p / (1 - p))
    target = float(y.mean())

    # mean(sigmoid(logit + b)) rises with b, so bisect for the b that hits the target
    lo, hi = -10.0, 10.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if float(torch.sigmoid(logit + mid).mean()) < target:
            lo = mid
        else:
            hi = mid
    b = (lo + hi) / 2

    p_adj = torch.sigmoid(logit + b).clamp(1e-6, 1 - 1e-6)
    return float(torch.nn.functional.binary_cross_entropy(p_adj, y))

def run_personal(clients, local_val_loss, n_rounds, epochs,mu_start=0.1, warmup=5):

    # clients: data from different hospitals: list of {"name", "train": (X, y), "val": (X, y)}
     # local_val_loss: {name: validation BCE of that hospital's local-only model}


    #Get weights and return as a dictionary of tensors
     global_w = get_weights(Model())

     v = {}
     mu = {}
     history = []

     #Iterate over all hospitals
     for client in clients:
        name=client["name"]
        copy_of_global = {}
        mu[name] = mu_start

        #Copy global initialization into all clients
        for k,t in global_w.items():
          copy_of_global[k] = t.clone()
        v[name] = copy_of_global

    
     for r in range(n_rounds):

        

        #Contains the actual weights of each hospital model
        updates=[]

        #Impacts what weight a hospital will have on global model
        counts=[]

       
        global_loss = {}

        #This is FedAvg without a leash
        for client in clients:
            #Create local weights
            w = local_update(Model(), global_w, client["train"], mu=0, epochs=epochs)
            updates.append(w)
            counts.append(len(client["train"][1]))

        #Creates global model based on weighted avg from patients
        global_w = aggregate(updates, counts)

        
        #Score the new global model on each hospital's VALIDATION data
        for client in clients:
            name = client["name"]
            X_val, y_val = client["val"]
            global_loss[name] = recal_bce(global_w, X_val, y_val)


        #Adjust mu
        # Global at least as good as local-only: double mu (shorter leash).
        # Otherwise halve mu (longer leash).
        for client in clients:
            name = client["name"]
            if r>=warmup:
                if global_loss[name]<=local_val_loss[name]:
                 mu[name]=2*mu[name]
                else:
                 mu[name]=mu[name]/2
                mu[name] = min(max(mu[name], 0.01), 1.0)

        #Personal models. These are NEVER averaged.
        #Notice that the local models do not change mu, they
        # just set it for the persona models 
        for client in clients:
             name = client["name"]
             v[name] = local_update(Model(), global_w, client["train"],
                                mu=mu[name], epochs=epochs, init_weights=v[name])
           
        #Record everything important for that round
        for client in clients:
            name = client["name"]
            row = {
             "round": r,
             "hospital": name,
              "mu": mu[name],
              "global_loss": global_loss[name],
             "local_val_loss": local_val_loss[name],
              "drift": drift(v[name], global_w),
              }
            history.append(row)

     return global_w, v, mu, history