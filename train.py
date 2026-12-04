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

from env.go_env import GoEnv
from model.network import GoNet
from mcts.mcts import MCTS

class AlphaZeroTrainer:
    """AlphaZero 스타일의 자가 대국 및 학습을 총괄하는 트레이너 클래스"""
    def __init__(
        self, board_size=9, num_channels=64, num_res_blocks=4, lr=0.001, checkpoint_path=None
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
        if checkpoint_path:
            checkpoint = torch.load(
                checkpoint_path, map_location=self.device, weights_only=True
            )
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                model_state = checkpoint["model_state_dict"]
                if "optimizer_state_dict" in checkpoint:
                    self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                self.start_iteration = int(checkpoint.get("iteration", 0))
            elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                model_state = checkpoint["state_dict"]
                self.start_iteration = int(checkpoint.get("iteration", 0))
            else:
                # 기존에 저장한 순수 state_dict 체크포인트도 그대로 불러옵니다.
                model_state = checkpoint

            self.model.load_state_dict(model_state)
            if self.start_iteration == 0:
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

    def save_checkpoint(self, iteration, checkpoint_dir="checkpoint"):
        """모델, optimizer 상태와 iteration을 저장합니다."""
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "iteration": iteration,
            "board_size": self.board_size,
            "num_channels": self.num_channels,
            "num_res_blocks": self.num_res_blocks,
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
        checkpoint_every=5,
        evaluation_every=5,
        evaluation_games=10,
        evaluation_simulations=25,
    ):
        """전체 학습 루프 실행 함수"""
        os.makedirs("checkpoint", exist_ok=True)

        if checkpoint_every <= 0 or evaluation_every <= 0:
            raise ValueError("checkpoint_every와 evaluation_every는 1 이상이어야 합니다.")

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
            loss = self.train_network(batch_size=64, steps=training_steps)
            if loss is None:
                print("  > 학습 건너뜀: 리플레이 버퍼가 비어 있습니다.")
            else:
                print(f"  > 학습 완료! Loss: {loss:.4f}")

            # 모델과 optimizer 상태를 주기적으로 저장합니다.
            if iteration % checkpoint_every == 0 or iteration == final_iteration:
                self.save_checkpoint(iteration)

            # 평가 색을 교대로 두어 흑/백 선후수 편향을 줄입니다.
            if iteration % evaluation_every == 0 or iteration == final_iteration:
                result = self.evaluate_vs_random(
                    games=evaluation_games,
                    num_simulations=evaluation_simulations,
                )
                print(
                    "무작위 봇 평가: "
                    f"{result['wins']}승 {result['losses']}패 {result['draws']}무 / "
                    f"승률 {result['win_rate']:.1%}, "
                    f"무승부 포함 점수율 {result['score_rate']:.1%}"
                )

        self.start_iteration = final_iteration


if __name__ == "__main__":
    default_checkpoint = None
    if os.path.exists("checkpoint/latest.pth"):
        default_checkpoint = "checkpoint/latest.pth"
    elif os.path.exists("checkpoint/go_net_iter_10.pth"):
        default_checkpoint = "checkpoint/go_net_iter_10.pth"

    parser = argparse.ArgumentParser(description="9x9 바둑 AlphaZero 학습")
    parser.add_argument(
        "--checkpoint",
        default=default_checkpoint,
        help="불러올 체크포인트 경로 (기본값: latest 또는 기존 iter_10)",
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--games-per-iteration", type=int, default=5)
    parser.add_argument("--simulations", type=int, default=50)
    parser.add_argument("--training-steps", type=int, default=20)
    parser.add_argument("--evaluation-games", type=int, default=10)
    args = parser.parse_args()

    trainer = AlphaZeroTrainer(
        board_size=9,
        num_channels=32,
        num_res_blocks=2,
        lr=0.001,
        checkpoint_path=args.checkpoint,
    )

    print("9x9 바둑 AlphaZero 학습을 시작합니다.")
    trainer.run_training_loop(
        num_iterations=args.iterations,
        games_per_iteration=args.games_per_iteration,
        num_simulations=args.simulations,
        training_steps=args.training_steps,
        evaluation_games=args.evaluation_games,
    )
