from train import AlphaZeroTrainer
import torch
import numpy as np
from env.go_env import GoEnv
from mcts.mcts import MCTS
trainer=AlphaZeroTrainer(checkpoint_path='checkpoint/latest.pth')
model=trainer.model
env=GoEnv(komi=5.5)
mcts = MCTS(model, c_puct=1.414, num_simulations=100)

black_value=[]
white_value=[]
pass_probs=[]
count=0
actions=[]
win_history=[]
for game in range(20):
        env.reset()
        while not env.done:
                # 초반 30수까지는 temperature=1.0을 주어 다양한 수 탐색(Exploration) 유도
                # 이후에는 temperature=0으로 수렴하여 가장 확실한 수 선택
                policy,value=mcts._evaluate_state(env)

                temperature = 1.0 #if env.step_count < 30 else 0.1
                policy_probs, action = mcts.get_action_prob(env, temperature=temperature)
                # 현재 상태와 MCTS가 계산한 확률 분포 저장     
                # 한 수 진행
                s, _, done,win = env.step(action)
                count+=1
        win_history.append(win['winner'])
black_winrate=win_history.count(1.0)/len(win_history)
white_winrate=win_history.count(-1.0)/len(win_history)
print(black_winrate,white_winrate)
import matplotlib.pyplot as plt
'''env.render()
print('winner',win['winner'])

x_b=np.arange(len(black_value))
black_value=np.array(black_value)
x_w=np.arange(len(white_value))
white_value=np.array(white_value)
fig,axes=plt.subplots(1,2,sharey=True)

axes[0].plot(x_b,black_value)
axes[1].plot(x_w,white_value)
plt.show()'''


