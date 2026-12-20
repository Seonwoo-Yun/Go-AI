import numpy as np
import torch
import matplotlib.pyplot as plt
from train import AlphaZeroTrainer

checkpoint=torch.load('checkpoint/latest.pth')
losses=checkpoint['losses']
y=np.array(losses)
x=np.arange(1,len(y)+1)
plt.plot(x,y)
plt.xlabel('iterations')
plt.ylabel('loss')
plt.show()