import math
import random
import numpy as np
import matplotlib.pyplot as plt
from torch import relu
from micrograd.engine import Value
from micrograd.nn import Neuron, Layer, MLP

from sklearn.datasets import make_moons, make_blobs
X, y = make_moons(n_samples=100, noise=0.1)

y = y*2 - 1 # make y be -1 or 1
# visualize in 2D
# plt.figure(figsize=(5,5))
# plt.scatter(X[:,0], X[:,1], c=y, s=20, cmap='jet')
# plt.savefig("moons.png")
model = MLP(2, [4, 4, 4, 4, 1])

for step in range(100):
    step_size = 1.0 - 0.9*step/100
    y_pred = list(map(model, X))
    data_loss = sum((1 - y[i]* y_pred[i]).relu() for i in range(len(y_pred))) / len(y_pred)
    reg_loss = sum((p*p for p in model.parameters()))/len(model.parameters())
    total_loss = data_loss + reg_loss
    model.zero_grad()
    accuracy = [(yi > 0) == (scorei.data > 0) for yi, scorei in zip(y, y_pred)]
    print(f"step {step}: data_loss={data_loss.data:.3f}, reg_loss={reg_loss.data:.3f}, total_loss={total_loss.data:.3f} accuracy={sum(accuracy)/len(accuracy):.3f}")
    total_loss.backward()
    for p in model.parameters():
        p.data -= step_size * p.grad


h = 0.25
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))
Xmesh = np.c_[xx.ravel(), yy.ravel()]
inputs = [list(map(Value, xrow)) for xrow in Xmesh]
scores = list(map(model, inputs))
Z = np.array([s.data > 0 for s in scores])
Z = Z.reshape(xx.shape)

fig = plt.figure()
plt.contourf(xx, yy, Z, cmap=plt.cm.Spectral, alpha=0.8)
plt.scatter(X[:, 0], X[:, 1], c=y, s=40, cmap=plt.cm.Spectral)
plt.xlim(xx.min(), xx.max())
plt.ylim(yy.min(), yy.max())
plt.savefig("moons_final.png")
    
    



