
import copy, os, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(1)

Test_amt= 0.20
Epochs = 100
L_MLP = 0.45
LR= {"Full-batch GD": 0.1, "Pure SGD": 0.001, "Full-batch Adam": 0.01}
SIZES= [0.10, 0.25, 0.50, 1.00]
Seeds = [0, 1, 2]

from sklearn.datasets import load_diabetes
diabetes =load_diabetes()
X_all= diabetes.data.astype(np.float32)
y_all = diabetes.target.astype(np.float32)
pd.DataFrame(X_all, columns=diabetes.feature_names).assign(target=y_all).head()

X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=TEST_FRACTION, random_state=320)
x_scaler=StandardScaler().fit(X_tr)
y_scaler=StandardScaler().fit(y_tr.reshape(-1, 1))
to_t= lambda a: torch.tensor(a, dtype=torch.float32)
X_tr, X_te = to_t(x_scaler.transform(X_tr)), to_t(x_scaler.transform(X_te))
y_tr= to_t(y_scaler.transform(y_tr.reshape(-1, 1)))
y_te= to_t(y_scaler.transform(y_te.reshape(-1, 1)))
print("train:", len(X_tr), " test:", len(X_te))

def mlp():
    return nn.Sequential(
        nn.Linear(10, 32),
        nn.ReLU(),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
    )
loss_fn = nn.MSELoss()

def full_loss(model, X, y):
    with torch.no_grad():
        return loss_fn(model(X), y).item()

def r_sq(model, X, y):
    with torch.no_grad():
        return 1 - ((model(X) - y)**2).mean().item() / y.var(unbiased=False).item()

def train_full_batch_gd(init_model, X, y, epochs=Epochs):
    model = copy.deepcopy(init_model)
    opt = torch.optim.SGD(model.parameters(), lr=LR["Full-batch GD"])
    losses = [full_loss(model, X, y)]
    for epoch in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        opt.step()
        losses.append(full_loss(model, X, y))
    return np.array(losses), model

def train_pure_sgd(init_model, X, y, epochs=EPOCHS, seed=0):
    model = copy.deepcopy(init_model)
    opt = torch.optim.SGD(model.parameters(), lr=LR["Pure SGD"])
    gen = torch.Generator().manual_seed(seed)
    losses = [full_loss(model, X, y)]


    for epoch in range(epochs):
        order= torch.randperm(len(X), generator=gen)
        for i in order:
            opt.zero_grad()
            loss=loss_fn(model(X[i:i+1]), y[i:i+1])
            loss.backward()
            opt.step()
        losses.append(full_loss(model, X, y))
    return np.array(losses), model



def train_full_batch_adam(init_model, X, y,epochs=Epochs):
    model= copy.deepcopy(init_model)
    opt= torch.optim.Adam(model.parameters(), lr=LR["Full-batch Adam"])
    losses = [full_loss(model,X, y)]


    for epoch in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        opt.step()
        losses.append(full_loss(model, X, y))
    return np.array(losses), model



def epochs_to_threshold(losses, L):
    hit =np.flatnonzero(losses <= L)
    return int(hit[0]) if hit.size else np.nan

METHODS =list(LR)
