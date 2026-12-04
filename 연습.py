from collections import deque
import random
import torch
import numpy as np
batch_size=64
batch_N=8
max_len=2000
memory=deque(maxlen=max_len)
A=[np.zeros((3,9,9),dtype=np.float32) for _ in range(max_len)]
B=[np.zeros(82) for _ in range(max_len)]
C=[random.choice([-1.0,1.0]) for _ in range(max_len)]
data=[(a,b,c) for a,b,c in zip(A,B,C)]
memory.extend(data)

for _ in range(batch_N):
    data=random.sample(memory,batch_size)
    states,policy_probs,rewards=zip(*data)
    prob_logits,value_logits=model(states)[:-1],model(states[-1])
    loss=(value_logits-rewards)**2-torch.sum(torch.log_softmax(prob_logits)*policy_probs)/batch_size
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()