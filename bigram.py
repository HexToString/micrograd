import math
import random
import numpy as np
import matplotlib.pyplot as plt
from torch import logit, relu
from micrograd.engine import Value
from micrograd.nn import Neuron, Layer, MLP


stoi = {ch: i for i, ch in enumerate('.abcdefghijklmnopqrstuvwxyz')}
itos = {stoi_value: stoi_key for stoi_key, stoi_value in stoi.items()}


def one_hot(i, n):
    return [1 if j == i else 0 for j in range(n)]

def one_hot_to_string(one_hot_vec):
    return itos[one_hot_vec.index(1)]

xs = []
ys = []
count = 0
with open('names.txt') as f:
    for name in f:
        name = '.' + name.strip() + '.'
        for ch1, ch2 in zip(name[:], name[1:]):
            xs.append(one_hot(stoi[ch1], 27))
            ys.append(stoi[ch2])
        count += 1
        if count == 1:
            break

print(xs, ys)
model = MLP(27, [27])
total_step = 100
for step in range(total_step):
    model.zero_grad()
    step_size = 1.0 - 0.9*(step+1)/total_step
    logits_list = list(map(model, xs))
    # print(logits_list[0][0], type(logits_list[0][0]), logits_list[0][0].exp())

    fake_counts_list = [[item.exp() for item in y_pred]for y_pred in logits_list]
    # logit = log(pi / p0) [-inf, +inf]
    # actually, fake_count is Odds = pi / p0 [0, +inf]
    # prob  [0, 1]
    # log(p) [-inf, 0]
    probs_list = [[item / sum(fake_counts) for item in fake_counts] for fake_counts in fake_counts_list]
    print(sum(probs_list[0]), len(probs_list), len(probs_list[0]))
    neg_log_probs_list = [[ -item.log() for item in probs] for probs in probs_list]
    total_loss = 0
    for idx in range(len(xs)):
        print("input:", 
              one_hot_to_string(xs[idx]), 
              "should be:", itos[ys[idx]], 
              "predicted:", probs_list[idx][ys[idx]],
              "neg_log_prob:", neg_log_probs_list[idx][ys[idx]])
        total_loss += neg_log_probs_list[idx][ys[idx]]
    total_loss = total_loss / len(xs)
    # total_loss = F.cross_entropy(logits_list, ys)
    print("total_loss:", total_loss, step)

    total_loss.backward()
    for p in model.parameters():
        p.data -= step_size * p.grad


logits_list = list(map(model, xs))
fake_count_list = [[item.exp() for item in y_pred]for y_pred in logits_list]
probs_list = [[item.data / sum(logits) for item in logits] for logits in fake_count_list]

for idx in range(len(xs)):
    print("input:", one_hot_to_string(xs[idx]), "should be:", itos[ys[idx]])
    for str_key, index in stoi.items():
        print(str_key, '->', probs_list[idx][index])






    



