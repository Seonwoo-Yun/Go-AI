import argparse
import os
import random
import re
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from tqdm import tqdm
import matplotlib.pyplot as plt

from env.go_env import GoEnv
from model.network import GoNet
from mcts.mcts import MCTS

class AlphaZeroTrainer:
    """AlphaZero 스타일의 자가 대국 및 학습을 총괄하는 트레이너 클래스"""
    def __init__(
        self, board_size=9, num_channels=32, num_res_blocks=2, lr=0.001, checkpoint_path=None
    ):
        self.board_size = board_size
        self.num_channels = num_channels
        self.num_res_blocks = num_res_blocks
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"사용 중인 학습 장치(Device): {self.device}")

        # 신경망 및 옵티마이저 초기화
        self.model = GoNet(board_size=board_size, num_channels=num_channels, num_res_blocks=num_res_blocks).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.start_iteration = 0
        self.losses=[]

        if checkpoint_path:
            checkpoint = torch.load(
                checkpoint_path, map_location=self.device, weights_only=True
            )
            
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.losses=checkpoint['losses']
            if "iteration" in checkpoint:
                self.start_iteration = int(checkpoint["iteration"])
            else:
                match = re.search(r"go_net_iter_(\d+)\.pth$", os.path.basename(checkpoint_path))
                if match:
                    self.start_iteration = int(match.group(1))
            print(
                f"사전 학습 체크포인트 로드: {checkpoint_path} "
                f"(시작 iteration: {self.start_iteration})"
            )

        # 손실 함수 정의 (Policy: CrossEntropy, Value: MSE)
        self.policy_loss_fn = nn.CrossEntropyLoss()
        self.value_loss_fn = nn.MSELoss()

        # 최근 기보를 저장할 리플레이 버퍼 (Replay Buffer)
        self.memory = deque(maxlen=20000)

    def execute_self_play(self, num_simulations=50):
        """한 판의 자가 대국을 진행하고, (상태, MCTS 정책 확률, 최종 승패 보상) 데이터를 수집합니다."""
        env = GoEnv(board_size=self.board_size)
        mcts = MCTS(
            self.model,
            c_puct=3.2,
            num_simulations=num_simulations,
            add_root_noise=True,
            dirichlet_alpha=0.3,
            noise_fraction=0.25,
        )
        
        game_history = []  # [(state, policy_probs, current_player), ...]
        opening_passes = {1: 0, -1: 0}

        while not env.done:
            policy_probs, action = mcts.get_action_prob(env, temperature=1.0)
            if env.step_count < 20 and action == env.pass_action:
                opening_passes[env.current_player] += 1
            
            # 현재 상태와 MCTS가 계산한 확률 분포 저장
            game_history.append((env.get_encoded_state(), policy_probs, env.current_player))
            
            # 한 수 진행
            _, _, done, _ = env.step(action)

        winner = env.winner
        result = {1: "흑승", -1: "백승", 0: "무승부"}[winner]
        print(
            f'{result}'
            f"첫 20수 패스 흑 {opening_passes[1]}회 / 백 {opening_passes[-1]}회"
        )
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
        if batch_size <= 0 or steps <= 0:
            raise ValueError("batch_size와 steps는 1 이상이어야 합니다.")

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

            # Go 규칙은 보드의 회전/반사에 대해 동일하다. 같은 기보를
            # 8개 대칭 중 임의의 하나로 바꿔 좌표 고착을 줄인다.
            batch_states, batch_policies = self._augment_dihedral(
                batch_states, batch_policies
            )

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

    def _augment_dihedral(self, states, policies):
        """상태와 9x9 착수 정책을 같은 회전/반사 변환으로 증강한다."""
        batch_size = states.size(0)
        rotations = torch.randint(0, 4, (batch_size,), device=states.device)
        reflect = torch.randint(0, 2, (batch_size,), device=states.device, dtype=torch.bool)
        augmented_states = torch.empty_like(states)
        augmented_policies = torch.empty_like(policies)
        board_actions = self.board_size * self.board_size

        for i in range(batch_size):
            state = torch.rot90(states[i], int(rotations[i].item()), dims=(-2, -1))
            policy = policies[i, :board_actions].view(self.board_size, self.board_size)
            policy = torch.rot90(policy, int(rotations[i].item()), dims=(-2, -1))
            if reflect[i]:
                state = torch.flip(state, dims=(-1,))
                policy = torch.flip(policy, dims=(-1,))
            augmented_states[i] = state
            augmented_policies[i, :board_actions] = policy.reshape(-1)
            augmented_policies[i, board_actions] = policies[i, board_actions]

        return augmented_states, augmented_policies

    def save_checkpoint(self, iteration,losses, checkpoint_dir="checkpoint"):
        """모델, optimizer 상태와 iteration을 저장합니다."""
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "iteration": iteration,
            "board_size": self.board_size,
            "num_channels": self.num_channels,
            "num_res_blocks": self.num_res_blocks,
            "losses":losses
        }
        paths = [
            os.path.join(checkpoint_dir, f"go_net_iter_{iteration}.pth"),
            os.path.join(checkpoint_dir, "latest.pth"),
        ]
        for path in paths:
            temporary_path = path + ".tmp"
            torch.save(checkpoint, temporary_path)
            os.replace(temporary_path, path)
        print(f"체크포인트 저장됨: {paths[0]} (latest.pth 갱신)")

    def evaluate_vs_random(self, games=10, num_simulations=25):
        """색을 번갈아 가며 무작위 봇과 대국하고 점수 기준 승률을 반환합니다."""
        if games <= 0:
            raise ValueError("games는 1 이상이어야 합니다.")

        self.model.eval()
        mcts = MCTS(self.model, c_puct=1.414, num_simulations=num_simulations)
        wins = losses = draws = 0

        for game_index in range(games):
            env = GoEnv(board_size=self.board_size)
            ai_player = 1 if game_index % 2 == 0 else -1

            while not env.done:
                if env.current_player == ai_player:
                    _, action = mcts.get_action_prob(env, temperature=0)
                else:
                    valid_moves = env.get_valid_moves()
                    valid_actions = np.flatnonzero(valid_moves)
                    action = int(np.random.choice(valid_actions))
                _, _, _, _ = env.step(action)
            print(env.render())
            print(env.winner)
            if env.winner == ai_player:
                wins += 1
            elif env.winner == -ai_player:
                losses += 1
            else:
                draws += 1

        win_rate = wins / games
        score_rate = (wins + 0.5 * draws) / games
        return {
            "games": games,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "win_rate": win_rate,
            "score_rate": score_rate,
        }

    def run_training_loop(
        self,
        num_iterations=100,
        games_per_iteration=5,
        num_simulations=50,
        training_steps=20,
        checkpoint_every=5
    ):
        """전체 학습 루프 실행 함수"""
        os.makedirs("checkpoint", exist_ok=True)
        final_iteration = self.start_iteration + num_iterations
        for iteration in tqdm(range(self.start_iteration + 1, final_iteration + 1)):
            print(f"\n--- [Iteration {iteration} / {final_iteration}] 자가 대국 데이터 수집 중 ---")
            
            self.model.eval() # 자가 대국 시에는 평가 모드
            iteration_data = []

            for g in range(games_per_iteration):
                game_data = self.execute_self_play(num_simulations=num_simulations)
                iteration_data.extend(game_data)
                print(f"  > 대국 {g + 1}/{games_per_iteration} 완료 (수집된 샘플: {len(game_data)}개)")

            # 리플레이 버퍼에 데이터 추가
            self.memory.extend(iteration_data)

            print(f"--- 신경망 학습 시작 (버퍼 크기: {len(self.memory)}개) ---")
            loss = self.train_network(batch_size=32, steps=training_steps)
            if loss is None:
                print("  > 학습 건너뜀: 리플레이 버퍼가 비어 있습니다.")
            else:
                self.losses.append(loss)
                print(f"  > 학습 완료! Loss: {loss:.4f}")

            # 모델과 optimizer 상태를 주기적으로 저장합니다.
            if iteration % checkpoint_every == 0 or iteration == final_iteration:
                self.save_checkpoint(iteration,self.losses)


        self.start_iteration = final_iteration


if __name__ == "__main__":
    default_checkpoint = None
    if os.path.exists("checkpoint/latest.pth"):
        default_checkpoint = "checkpoint/latest.pth"

    parser = argparse.ArgumentParser(description="9x9 바둑 AlphaZero 학습")
    parser.add_argument(
        "--checkpoint",
        default=default_checkpoint,
        help="불러올 체크포인트 경로 (기본값: latest)",
    )
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--games-per-iteration", type=int, default=10)
    parser.add_argument("--simulations", type=int, default=200)
    parser.add_argument("--training-steps", type=int, default=8)
    args = parser.parse_args()
    trainer = AlphaZeroTrainer(
        board_size=9,
        num_channels=32,
        num_res_blocks=2,
        lr=0.001,
        checkpoint_path=args.checkpoint
    )
    print("9x9 바둑 AlphaZero 학습을 시작합니다.")
    trainer.run_training_loop(
        num_iterations=args.iterations,
        games_per_iteration=args.games_per_iteration,
        num_simulations=args.simulations,
        training_steps=args.training_steps
    )
    y=np.array(trainer.losses)
    x=np.arange(len(y))
    plt.plot(x,y)
    plt.xlabel('iterations')
    plt.ylabel('loss')
    plt.show()
