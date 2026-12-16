

import torch
import torch.nn.functional as F

words = []
sample_size = 10000
with open('name.txt') as f:
    for name in f:
        words.append(name.strip())
        if len(words) == sample_size:
            break
    # words = f.readlines()

chars = sorted(list(set(''.join(words))))
stoi = {ch: i+1 for i, ch in enumerate(chars)}
stoi['.'] = 0
itos = {i: ch for i, ch in enumerate(chars)}

vocab_size = len(itos)
block_size = 3
embed_size = 2
hidden_size = 100

def build_dataset(words):
    X, Y = [], []
    for word in words:
        context = [0]* block_size
        for ch in word + '.':
            X.append(context)
            Y.append(stoi[ch])
            context = context[1:] + [stoi[ch]]
    X = torch.tensor(X)
    Y = torch.tensor(Y)
    print(X.shape, Y.shape, X.dtype, Y.dtype)
    return X, Y
n1 = int(len(words)*0.8)
n2 = int(len(words)*0.9)
X_train, Y_train = build_dataset(words[:n1])
X_val, Y_val = build_dataset(words[n1:n2])
X_test, Y_test = build_dataset(words[n2:])

g = torch.Generator().manual_seed(123456789)
C = torch.rand(vocab_size, embed_size, generator=g)
W1 = torch.rand(block_size*embed_size, hidden_size, generator=g)
b1 = torch.rand(hidden_size, generator=g)
W2 = torch.rand(hidden_size, vocab_size, generator=g)
b2 = torch.rand(vocab_size, generator=g)

parameters = [C, W1, b1, W2, b2]
for p in parameters:
    p.requires_grad = True

max_steps = 100
learning_rate = 0.001
batch_size = 32
lossi = []
for i in range(max_steps):
    ix = torch.randint(0, len(X_train), (batch_size,), generator=g)
    x_b = X_train[ix] # [batch_size, block_size]
    y_b = Y_train[ix] # [batch_size]
    embed_x = C[x_b] # [batch_size, block_size, embed_size]
    embed_x = embed_x.view(embed_x.shape[0], -1) # [batch_size, block_size*embed_size]
    hresult = torch.tanh(embed_x @ W1 + b1) # [batch_size, hidden_size]
    logits = hresult @ W2 + b2 # [batch_size, vocab_size]
    loss = F.cross_entropy(logits, y_b)
    loss.backward()

