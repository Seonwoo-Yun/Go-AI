import math
import numpy as np
import torch
import torch.nn.functional as F

class Node:
    """MCTS 탐색 트리의 각 노드(국면)를 정의하는 클래스"""
    def __init__(self, prior, parent=None):
        self.visit_count = 0      # 방문 횟수 (N)
        self.value_sum = 0.0      # 누적 가치 합산 (W)
        self.prior = prior        # 신경망이 예측한 해당 행동의 사전 확률 (P)
        self.parent = parent      # 부모 노드
        self.children = {}        # 자식 노드 딕셔너리 {action: Node}

    @property
    def q_value(self):
        """평균 가치 (Q = W / N). 방문한 적 없다면 0.0 반환"""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def is_leaf(self):
        """자식 노드가 없으면 리프(Leaf) 노드"""
        return len(self.children) == 0


class MCTS:
    """
    AlphaZero 스타일의 PUCT(Polynomial Upper Confidence Trees) 기반 MCTS 탐색기
    """
    def __init__(
        self, model, c_puct=1.414, num_simulations=100,
        add_root_noise=False, dirichlet_alpha=0.3, noise_fraction=0.25,
    ):
        if dirichlet_alpha <= 0:
            raise ValueError("dirichlet_alpha는 양수여야 합니다.")
        if not 0.0 <= noise_fraction <= 1.0:
            raise ValueError("noise_fraction은 0~1이어야 합니다.")
        self.model = model
        self.c_puct = c_puct                  # 탐색(Exploration)과 집중(Exploitation)의 균형 계수
        self.num_simulations = num_simulations  # 한 수 둘 때마다 돌릴 시뮬레이션 횟수
        self.add_root_noise = add_root_noise
        self.dirichlet_alpha = dirichlet_alpha
        self.noise_fraction = noise_fraction

    def _evaluate_state(self, env):
        """현재 국면을 모델의 장치에서 평가하고, 원래 train/eval 모드를 복원합니다."""
        device = next(self.model.parameters()).device
        state_tensor = torch.as_tensor(
            env.get_encoded_state(), dtype=torch.float32, device=device
        ).unsqueeze(0)

        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                policy_logits, value = self.model(state_tensor)
        finally:
            self.model.train(was_training)

        policy = F.softmax(policy_logits, dim=1)[0].cpu().numpy()
        return policy, float(value.item())

    def search(self, env):
        """
        현재 환경(env) 상태를 기반으로 지정된 횟수만큼 MCTS 시뮬레이션을 수행하고,
        각 행동에 대한 방문 횟수 확률 분포(Policy Target)를 반환합니다.
        """
        if env.done:
            raise ValueError("종료된 게임에서는 MCTS 탐색을 할 수 없습니다.")

        root = Node(prior=1.0)
        
        # 1. 초기 루트 노드 확장 및 신경망 평가
        policy, _ = self._evaluate_state(env)

        valid_moves = env.get_valid_moves()
        policy = policy * valid_moves  # 유효하지 않은 수는 확률 0으로 마스킹
        sum_policy = np.sum(policy)
        if sum_policy > 0:
                    policy /= sum_policy
        else:
             policy = valid_moves.astype(np.float32) / np.sum(valid_moves)

        if self.add_root_noise and self.noise_fraction > 0:
            legal_actions = np.flatnonzero(valid_moves)
            noise = np.random.dirichlet(
                np.full(len(legal_actions), self.dirichlet_alpha, dtype=np.float64)
            ).astype(np.float32)
            policy[legal_actions] = (
                (1.0 - self.noise_fraction) * policy[legal_actions]
                + self.noise_fraction * noise
            )
        

        # 루트 노드 자식들 생성
        for action in range(env.action_size):
            if valid_moves[action] > 0:
                root.children[action] = Node(prior=policy[action], parent=root)

        # 2. 지정된 횟수만큼 시뮬레이션 반복
        for _ in range(self.num_simulations):
            node = root
            sim_env = env.clone()       # MCTS 탐색을 위한 가상 환경 복제

            # --- [Step A: Selection (선택)] ---
            # 리프 노드에 도달할 때까지 PUCT 값이 가장 높은 자식을 타고 내려감
            while not node.is_leaf():
                best_action, node = self._select_child(node, sim_env)
                _, _, done, _ = sim_env.step(best_action)
                if done:
                    break

            # --- [Step B: Expansion & Evaluation (확장 및 평가)] ---
            value = 0.0
            if not sim_env.done:
                # 게임이 끝나지 않았다면 신경망을 통해 현재 국면 평가
                policy, value = self._evaluate_state(sim_env)

                valid_moves = sim_env.get_valid_moves()
                policy = policy * valid_moves
                sum_policy = np.sum(policy)
                if sum_policy > 0:
                    policy /= sum_policy
                else:
                    policy = valid_moves.astype(np.float32) / np.sum(valid_moves)
                

                # 새로 도달한 리프 노드에 자식 확장
                for action in range(sim_env.action_size):
                    if valid_moves[action] > 0:
                        node.children[action] = Node(prior=policy[action], parent=node)
            else:
                # 게임이 끝났다면 가상 환경의 승패 결과 반영 (현재 플레이어 관점 보상)
                value = float(sim_env.winner * sim_env.current_player)

            # --- [Step C: Backpropagation (역전파)] ---
            # 탐색 경로를 거슬러 올라가며 방문 횟수(N)와 가치 합산(W) 업데이트
            # 턴이 바뀔 때마다 관점이 반대(-value)가 됨을 주의
            # value는 리프에서 둘 차례인 플레이어 관점입니다. 자식 노드에는
            # 그 수를 둔 부모 플레이어 관점으로 저장해 PUCT에서 바로 비교합니다.
            current_value=value  
            while node is not None:
                node.visit_count += 1
                node.value_sum += current_value
                current_value = -current_value  # 상대방 관점으로 전환
                node = node.parent

        # 3. 루트 노드 직계 자식들의 방문 횟수를 바탕으로 행동 확률 분포 계산
        action_visits = np.zeros(env.action_size, dtype=np.float32)
        for action, child in root.children.items():
            action_visits[action] = child.visit_count

        return action_visits

    def _select_child(self, node, env):
        """
        PUCT 공식을 사용하여 현재 노드에서 가장 유망한 자식 노드를 선택합니다.
        PUCT = Q(s, a) + U(s, a)
        U(s, a) = c_puct * P(s, a) * (sqrt(sum N) / (1 + N(s, a)))
        """
        best_score = -float('inf')
        best_action = -1
        best_child = None

        # 분모 계산을 위한 총 부모 방문 횟수 제곱근 준비
        total_visits = sum(child.visit_count for child in node.children.values())
        sqrt_total_visits = math.sqrt(total_visits + 1e-8)

        for action, child in node.children.items():
            # 악명 높은 PUCT 수식 적용
            u_score = self.c_puct * child.prior * (sqrt_total_visits / (1 + child.visit_count))
            # 자식 노드 Q는 자식 상태의 플레이어(부모의 상대) 관점이다.
            # 부모는 자신의 관점에서 유리한 자식을 선택하므로 부호를 뒤집는다.
            score = -child.q_value + u_score

            if score > best_score:
                best_score = score
                best_action = action
                best_child = child

        return best_action, best_child

    def get_action_prob(self, env, temperature=1.0):
        """
        MCTS 탐색 결과(방문 횟수)를 기반으로 최종 착수할 행동 확률을 계산합니다.
        - temperature = 1.0: 방문 횟수에 비례한 확률적 선택 (학습용 Self-Play 시 탐험 유도)
        - temperature -> 0: 가장 많이 방문한 최적의 수만 선택 (실전 대국 / 평가용)
        """
        if not np.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature는 유한한 0 이상 값이어야 합니다.")

        action_visits = self.search(env)

        if temperature == 0:
            # 가장 방문 횟수가 많은 행동 1개만 1.0, 나머지는 0.0
            valid_moves = env.get_valid_moves()
            valid_actions = np.flatnonzero(valid_moves)
            best_action = valid_actions[np.argmax(action_visits[valid_actions])]
            probs = np.zeros_like(action_visits)
            probs[best_action] = 1.0
            return probs, best_action

        # Temperature 적용
        action_visits = action_visits ** (1.0 / temperature)
        sum_visits = np.sum(action_visits)
        if sum_visits > 0:
            probs = action_visits / sum_visits
        else:
            # 방문 횟수가 모두 0인 예외 상황 시 유효한 수 중에서 균등 선택
            valid_moves = env.get_valid_moves()
            probs = valid_moves.astype(np.float32) / np.sum(valid_moves)

        # 확률 분포에 따라 샘플링 또는 최빈값 선택
        action = np.random.choice(len(probs), p=probs)
        return probs, action


