import torch
from torch import nn
from fl.client import predict
from fl.client import local_update
from fl.model import Model, get_weights
from fl.server import aggregate
from fl.data import load_center
import matplotlib.pyplot as plt

NAMES ={0: "Cleveland", 1: "Hungary", 2: "Switzerland", 3: "Long Beach VA"}

def bce_loss(weights, X, y):

    #Call a model to create a prediction
    probs=predict(weights,X)


    #Create a loss function and call it based on model predictions
    loss_fn = nn.BCELoss()
    loss = loss_fn(probs, y)  

    #Return loss as a plain python float
    return loss.item()

def local_curve(train, val, epochs=200, tol=1e-4,window=20, seed=0):

    torch.manual_seed(seed)
    #Start with fresh weights: get_weights(Model())
    weights = get_weights(Model())

    #Make two empty lists: train_losses and val_losses
    train_losses=[]
    val_losses=[]

    #Record the loss before any training (epoch 0)
    train_losses.append(bce_loss(weights, *train))
    val_losses.append(bce_loss(weights, *val))

    converged = False
    epoch = 0

    while epoch < epochs:
        # Train one epoch and carry the weights forward
        weights = local_update(Model(), weights, train, mu=0.0, epochs=1)

        # Record both losses
        train_losses.append(bce_loss(weights, *train))
        val_losses.append(bce_loss(weights, *val))
        epoch += 1

        if has_converged(val_losses, window, tol):
            converged = True
            break

    return train_losses, val_losses, converged



def has_converged(val_losses, window=20, tol=1e-4):

    converged = False
    # Stopping check, once there are two full windows of history
    if len(val_losses) >= 2 * window:
    
        #Average the losses from the previous "window (an int)" run
        recent = sum(val_losses[-window:]) / window
    
        #Average the losses from the last "2*window" runs
        #before the new window has started
        previous = sum(val_losses[-2 * window:-window]) / window
    
        #If very little change occured, then assume model converged
        if abs(previous - recent) < tol:
            converged = True

    return converged
                    


def fedAvg_curve(epochs=200, tol=1e-4,window=20, seed=0):


        torch.manual_seed(seed)

        #Initialize global model
        global_w = get_weights(Model()) 

        
        clients=[] 

        for center in [0, 1, 2, 3]:
            train, val, test = load_center(center, seed=seed)
            clients.append({"name": NAMES[center], "train": train, "val": val})
    
        #Make two empty lists: train_losses and val_losses
        train_losses = {}
        val_losses = {}
        for client in clients:
         name = client["name"]
         train_losses[name] = []
         val_losses[name] = []
    
        #Record the loss before any training (epoch 0)
        for client in clients:
            name = client["name"]
            train_losses[name].append(bce_loss(global_w, *client["train"]))
            val_losses[name].append(bce_loss(global_w, *client["val"]))
                   
    
        converged = False
        epoch = 0


        while epoch < epochs:

            updates=[]
            counts=[]

            epoch += 1

            # Train one epoch and carry the weights forward
            for client in clients:
              w = local_update(Model(), global_w, client["train"], mu=0.0, epochs=1)
              updates.append(w)
              counts.append(len(client["train"][1]))

            #Update global model each round
            global_w = aggregate(updates, counts) 

            # Record both losses
            for client in clients:
             name = client["name"]
             train_losses[name].append(bce_loss(global_w, *client["train"]))
             val_losses[name].append(bce_loss(global_w, *client["val"]))
           
            all_converged = True
            #For each client, check if it has converged 
            #Record if all clients have converged
            for client in clients:
             name = client["name"]
             if not has_converged(val_losses[name], window, tol):
                all_converged = False

            if all_converged:
             converged = True
             break
    
        return train_losses, val_losses, converged


    

def personal_curve(local_val_loss,window=20,epochs=200, tol=1e-4, seed=0, warmup=5):


        torch.manual_seed(seed)

        #Initialize global model
        global_w = get_weights(Model()) 

        
        clients=[] 

        

        for center in [0, 1, 2, 3]:
            train, val, test = load_center(center, seed=seed)
            clients.append({"name": NAMES[center], "train": train, "val": val})
    
        #Make two empty lists: train_losses and val_losses
        train_losses = {}
        val_losses = {}
        mu_vals={}
        v={}

        for client in clients:
         name = client["name"]
         train_losses[name] = []
         val_losses[name] = []

         mu_vals[name] = 0.1

           # copy the starting global weights for this hospital
         copy_of_global = {}
         for k, t in global_w.items():
          copy_of_global[k] = t.clone()
         v[name] = copy_of_global

        #Record the loss before any training (epoch 0)
        for client in clients:
            name = client["name"]
            train_losses[name].append(bce_loss(v[name], *client["train"]))
            val_losses[name].append(bce_loss(v[name], *client["val"]))
    
        converged = False
        epoch = 0


        while epoch < epochs:

            updates=[]
            counts=[]

            epoch += 1

            # Train one epoch and carry the weights forward
            for client in clients:
              w = local_update(Model(), global_w, client["train"], mu=0.0, epochs=1)
              updates.append(w)
              counts.append(len(client["train"][1]))

            #Update global model each round
            global_w = aggregate(updates, counts) 

            # 1. µ rule, once past the warm-up
            for client in clients:
                name = client["name"]
                if epoch > warmup:
                    global_loss = bce_loss(global_w, *client["val"])
                    if global_loss <= local_val_loss[name]: 
                        mu_vals[name]=2*mu_vals[name]
                    else:
                        mu_vals[name] = mu_vals[name] / 2
                    mu_vals[name] = min(max(mu_vals[name], 0.01), 1.0)
            # 2. personal update
            for client in clients:
                name = client["name"]
                v[name] = local_update(Model(), global_w, client["train"],mu=mu_vals[name], epochs=1, init_weights=v[name])

            # Record both losses
            for client in clients:
             name = client["name"]
             train_losses[name].append(bce_loss(v[name], *client["train"]))
             val_losses[name].append(bce_loss(v[name], *client["val"]))
            all_converged = True
            #For each client, check if it has converged 
            #Record if all clients have converged
            for client in clients:
             name = client["name"]
             if not has_converged(val_losses[name], window, tol):
                all_converged = False

            if all_converged:
             converged = True
             break
    
        return train_losses, val_losses, converged


def plot_curves(local_val, fedavg_val, personal_val, filename):
    # Each argument is a dictionary: hospital name -> list of validation losses.
    # Draws one panel per hospital, with the three methods as three lines.

    # Make a 2 x 2 grid of panels, one for each hospital
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # NAMES maps center number -> hospital name; we only need the names
    names = list(NAMES.values())

    for i in range(4):
        name = names[i]

        # Pick this hospital's panel: row i // 2, column i % 2
        ax = axes[i // 2][i % 2]

        # One line per method; x-axis is the epoch (or round) number
        ax.plot(local_val[name], label="Local-only")
        ax.plot(fedavg_val[name], label="FedAvg")
        ax.plot(personal_val[name], label="Personal")

        # Label the panel
        ax.set_title(name)
        ax.set_xlabel("Epoch / round")
        ax.set_ylabel("Validation loss (BCE)")
        ax.legend()

    # Stop the panels from overlapping, then save and close the figure
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


if __name__ == "__main__":

    # Run a few seeds to see how much the curves vary
    for seed in [0]:

        # Local-only: one run per hospital
        local_val = {}          # name -> list of validation losses
        local_val_loss = {}     # name -> final validation loss (the µ rule's reference)
        local_converged = {}    # name -> True or False

        for center in [0, 1, 2, 3]:
            name = NAMES[center]
            train, val, test = load_center(center, seed=seed)

            t_losses, v_losses, conv = local_curve(train, val, seed=seed)

            local_val[name] = v_losses
            local_val_loss[name] = v_losses[-1]
            local_converged[name] = conv

        # FedAvg: all four hospitals trained together
        fed_train, fed_val, fed_conv = fedAvg_curve(seed=seed)

        # Personal models: uses the local-only losses as its reference
        per_train, per_val, per_conv = personal_curve(local_val_loss, seed=seed)

        # Print a summary: did each method converge, and after how long?
        print("Seed", seed)
        for name in NAMES.values():

            # Subtract 1 because index 0 is the loss before any training
            if local_converged[name]:
                print("  ", name, "local-only converged after", len(local_val[name]) - 1, "epochs")
            else:
                print("  ", name, "local-only DID NOT converge in", len(local_val[name]) - 1, "epochs")

        # FedAvg and personal each have one flag covering all four hospitals
        first = list(NAMES.values())[0]
        if fed_conv:
            print("   FedAvg converged after", len(fed_val[first]) - 1, "rounds")
        else:
            print("   FedAvg DID NOT converge in", len(fed_val[first]) - 1, "rounds")

        if per_conv:
            print("   Personal converged after", len(per_val[first]) - 1, "rounds")
        else:
            print("   Personal DID NOT converge in", len(per_val[first]) - 1, "rounds")

        # Print how much the loss changed over the last 20 epochs
        # Positive = still improving, negative = rising
        print("  Change in mean val loss over last 20 epochs:")
        for name in NAMES.values():
            for label, curves in [("local-only", local_val), ("FedAvg", fed_val), ("personal", per_val)]:
                v_losses = curves[name]
                recent = sum(v_losses[-20:]) / 20
                previous = sum(v_losses[-40:-20]) / 20
                print("   ", name, label, previous - recent)

        # Print the epoch where validation loss was lowest
        print("  Epoch of lowest val loss (lowest value, final value):")
        for name in NAMES.values():
            for label, curves in [("local-only", local_val), ("FedAvg", fed_val), ("personal", per_val)]:
                v_losses = curves[name]
                best_epoch = 0
                for i in range(len(v_losses)):
                    if v_losses[i] < v_losses[best_epoch]:
                        best_epoch = i
                print("   ", name, label, "epoch", best_epoch, "low", v_losses[best_epoch], "final", v_losses[-1])

        # Save one figure per seed
        plot_curves(local_val, fed_val, per_val, "curves_seed" + str(seed) + ".png")













