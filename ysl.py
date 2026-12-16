import warnings
warnings.filterwarnings("ignore")
import torch

def cmp(name, dt, t):
    extract = torch.all(t.grad == dt).item()
    close = torch.allclose(dt, t.grad)
    maxdiff = (dt - t.grad).abs().max().item()         
    print(name, "extract = ", extract, " close = ", close, " maxdiff = ", maxdiff)

X = torch.arange(1, 7, dtype=torch.float32, requires_grad=True).reshape(2,3)
Y = torch.arange(1, 13, dtype=torch.float32, requires_grad=True).reshape(3,4)
Z = X @ Y
W = X * X
loss = Z.sum()
parameters = [X, Y, Z, W]
for p in parameters:
    p.retain_grad() 

loss.backward()

dZ = torch.ones(Z.shape)
cmp("Z", dZ, Z)
# Zij = Xik * Ykj for k 
# dXik = dZij * Ykj for j  = dZ * YT
# dYkj = dZij * Xik for i = XT * dZ
