import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from tqdm import tqdm

from env.go_env import GoEnv
from model.network import GoNet
from mcts.mcts import MCTS

class AlphaZeroTrainer:
    """AlphaZero 스타일의 자가 대국 및 학습을 총괄하는 트레이너 클래스"""
    def __init__(self, board_size=9, num_channels=64, num_res_blocks=4, lr=0.001):
        self.board_size = board_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"사용 중인 학습 장치(Device): {self.device}")

        # 신경망 및 옵티마이저 초기화
        self.model = GoNet(board_size=board_size, num_channels=num_channels, num_res_blocks=num_res_blocks).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)

        # 손실 함수 정의 (Policy: CrossEntropy, Value: MSE)
        self.policy_loss_fn = nn.CrossEntropyLoss()
        self.value_loss_fn = nn.MSELoss()

        # 최근 기보를 저장할 리플레이 버퍼 (Replay Buffer)
        self.memory = deque(maxlen=20000)

    def execute_self_play(self, num_simulations=50):
        """한 판의 자가 대국을 진행하고, (상태, MCTS 정책 확률, 최종 승패 보상) 데이터를 수집합니다."""
        env = GoEnv(board_size=self.board_size)
        mcts = MCTS(self.model, c_puct=1.414, num_simulations=num_simulations)
        
        game_history = []  # [(state, policy_probs, current_player), ...]

        while not env.done:
            # 초반 30수까지는 temperature=1.0을 주어 다양한 수 탐색(Exploration) 유도
            # 이후에는 temperature=0으로 수렴하여 가장 확실한 수 선택
            temperature = 1.0 if env.step_count < 30 else 0.1
            
            policy_probs, action = mcts.get_action_prob(env, temperature=temperature)
            
            # 현재 상태와 MCTS가 계산한 확률 분포 저장
            game_history.append((env.get_encoded_state(), policy_probs, env.current_player))
            
            # 한 수 진행
            _, _, done, _ = env.step(action)

        winner = env.winner
        training_data = []

        # 게임이 끝난 후, 각 수순에 최종 승패 보상(-1.0 ~ 1.0)을 역으로 매핑하여 학습 데이터 생성
        for state, policy_probs, player in game_history:
            # 보상은 현재 수순을 둔 플레이어 기준 (승리: 1.0, 패배: -1.0, 무승부: 0.0)
            reward = float(winner * player) if winner != 0 else 0.0
            training_data.append((state, policy_probs, reward))

        return training_data

    def train_network(self, batch_size=64, steps=20):
        """리플레이 버퍼에서 무작위 미니배치를 지정된 횟수만큼 학습합니다."""
        if not self.memory:
            return None

        self.model.train()

        # 버퍼 데이터를 한 번만 텐서로 변환한 뒤, 각 업데이트마다 무작위 인덱스를 뽑습니다.
        states, target_policies, target_values = zip(*self.memory)
        states_t = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=self.device)
        target_policies_t = torch.as_tensor(
            np.asarray(target_policies), dtype=torch.float32, device=self.device
        )
        target_values_t = torch.as_tensor(
            np.asarray(target_values), dtype=torch.float32, device=self.device
        ).unsqueeze(1)

        sample_count = states_t.size(0)
        actual_batch_size = min(batch_size, sample_count)
        batch_losses = []

        for _ in range(steps):
            sampled_indices = random.sample(range(sample_count), actual_batch_size)
            batch_indices = torch.as_tensor(sampled_indices, dtype=torch.long, device=self.device)
            batch_states = states_t.index_select(0, batch_indices)
            batch_policies = target_policies_t.index_select(0, batch_indices)
            batch_values = target_values_t.index_select(0, batch_indices)

            out_policies, out_values = self.model(batch_states)
            p_log_softmax = torch.log_softmax(out_policies, dim=1)
            policy_loss = -torch.sum(batch_policies * p_log_softmax) / batch_states.size(0)
            value_loss = self.value_loss_fn(out_values, batch_values)
            total_loss = policy_loss + value_loss

            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            batch_losses.append(total_loss.detach().item())

        return float(np.mean(batch_losses))

    def run_training_loop(
        self, num_iterations=100, games_per_iteration=5, num_simulations=50, training_steps=20
    ):
        """전체 학습 루프 실행 함수"""
        os.makedirs("checkpoint", exist_ok=True)

        for iteration in tqdm(range(1, num_iterations + 1)):
            print(f"\n--- [Iteration {iteration} / {num_iterations}] 자가 대국 데이터 수집 중 ---")
            
            self.model.eval() # 자가 대국 시에는 평가 모드
            iteration_data = []

            for g in range(games_per_iteration):
                game_data = self.execute_self_play(num_simulations=num_simulations)
                iteration_data.extend(game_data)
                print(f"  > 대국 {g + 1}/{games_per_iteration} 완료 (수집된 샘플: {len(game_data)}개)")

            # 리플레이 버퍼에 데이터 추가
            self.memory.extend(iteration_data)

            print(f"--- 신경망 학습 시작 (버퍼 크기: {len(self.memory)}개) ---")
            loss = self.train_network(batch_size=64, steps=training_steps)
            if loss is None:
                print("  > 학습 건너뜀: 리플레이 버퍼가 비어 있습니다.")
            else:
                print(f"  > 학습 완료! Loss: {loss:.4f}")

            # 모델 가중치 주기적 저장
            if iteration % 5 == 0 or iteration == num_iterations:
                ckpt_path = f"checkpoint/go_net_iter_{iteration}.pth"
                torch.save(self.model.state_dict(), ckpt_path)
                print(f"체크포인트 저장됨: {ckpt_path}")


if __name__ == "__main__":
    # 트레이너 생성 및 학습 시작 (테스트를 위해 적은 횟수로 설정)
    trainer = AlphaZeroTrainer(board_size=9, num_channels=32, num_res_blocks=2, lr=0.001)
    
    print("9x9 바둑 알파제로 강화학습 루프를 시작합니다!")
    trainer.run_training_loop(
        num_iterations=10,          # 전체 이터레이션 횟수
        games_per_iteration=5,      # 이터레이션당 자가 대국 수
        num_simulations=100          # MCTS 시뮬레이션 횟수 (성능을 높이려면 100~200 이상으로 조절)
    )
