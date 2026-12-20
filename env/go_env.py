import numpy as np
from collections import deque

class GoEnv:
    """
    AlphaZero 스타일 강화학습 및 MCTS를 위한 9x9 바둑 환경
    - 흑돌: 1, 백돌: -1, 빈칸: 0
    - 행동 공간(Action): 0 ~ 80 (9x9 좌표), 81 (Pass)
    """
    def __init__(self, board_size=9, komi=5.5, max_steps=200):
        if board_size <= 0:
            raise ValueError("board_size는 1 이상이어야 합니다.")
        if max_steps <= 0:
            raise ValueError("max_steps는 1 이상이어야 합니다.")
        self.board_size = board_size
        self.komi = komi
        self.max_steps = max_steps
        self.pass_action = board_size * board_size  # 81
        self.action_size = self.pass_action + 1     # 82
        self.reset()

    def reset(self):
        """게임을 초기 상태로 리셋합니다."""
        self.board = np.zeros((self.board_size, self.board_size), dtype=np.int8)
        self.current_player = 1       # 1: 흑(선공), -1: 백(후공)
        self.ko_point = None          # 패(Ko)로 인해 직후 턴에 착수 금지된 좌표 (r, c)
        self.consecutive_passes = 0   # 연속 패스 횟수 (2가 되면 대국 종료)
        self.step_count = 0
        self.done = False
        self.winner = 0               # 1: 흑승, -1: 백승, 0: 무승부/진행중
        self.black_score = 0.0
        self.white_score = 0.0
        return self.get_encoded_state()

    def clone(self):
        """MCTS 트리 탐색 시 현재 환경을 빠르게 복제하기 위한 메서드"""
        env = GoEnv(self.board_size, self.komi, self.max_steps)
        env.board = self.board.copy()
        env.current_player = self.current_player
        env.ko_point = self.ko_point
        env.consecutive_passes = self.consecutive_passes
        env.step_count = self.step_count
        env.done = self.done
        env.winner = self.winner
        env.black_score = self.black_score
        env.white_score = self.white_score
        return env

    def _get_neighbors(self, r, c):
        """상하좌우 인접 좌표를 반환합니다."""
        neighbors = []
        if r > 0: neighbors.append((r - 1, c))
        if r < self.board_size - 1: neighbors.append((r + 1, c))
        if c > 0: neighbors.append((r, c - 1))
        if c < self.board_size - 1: neighbors.append((r, c + 1))
        return neighbors

    def _get_group_and_liberties(self, board, r, c):
        """
        특정 좌표(r, c)에 연결된 돌 그룹(stone_group)과 활로(liberties) 집합을 반환합니다.
        """
        color = board[r, c]
        if color == 0:
            return set(), set()

        group = set()
        liberties = set()
        queue = deque([(r, c)])
        group.add((r, c))

        while queue:
            curr_r, curr_c = queue.popleft()
            for nr, nc in self._get_neighbors(curr_r, curr_c):
                if board[nr, nc] == 0:
                    liberties.add((nr, nc))
                elif board[nr, nc] == color and (nr, nc) not in group:
                    group.add((nr, nc))
                    queue.append((nr, nc))

        return group, liberties

    def _is_valid_place(self, r, c, player):
        """(r, c) 위치에 player가 착수하는 것이 합법적인지 검사합니다."""
        if not (0 <= r < self.board_size and 0 <= c < self.board_size):
            return False
        if player not in (1, -1):
            return False

        # 1. 이미 돌이 놓여있는 경우
        if self.board[r, c] != 0:
            return False

        # 2. 패(Ko) 위치인 경우
        if self.ko_point == (r, c):
            return False

        # 가상 보드에 돌을 놓아보며 따내기 및 자충수 판별
        temp_board = self.board.copy()
        temp_board[r, c] = player
        opponent = -player
        captured_any = False

        # 인접한 상대 돌 그룹의 활로가 0이 되는지 확인
        for nr, nc in self._get_neighbors(r, c):
            if temp_board[nr, nc] == opponent:
                opp_group, opp_liberties = self._get_group_and_liberties(temp_board, nr, nc)
                if len(opp_liberties) == 0:
                    captured_any = True

        # 상대 돌을 따내지 못했는데 내 돌 그룹의 활로가 0이라면 자충수(불법수)
        if not captured_any:
            _, my_liberties = self._get_group_and_liberties(temp_board, r, c)
            if len(my_liberties) == 0:
                return False

        return True

    def get_valid_moves(self):
        """
        현재 플레이어가 둘 수 있는 유효한 행동 마스크(크기 82의 0/1 배열)를 반환합니다.
        MCTS 및 신경망 출력 마스킹에 필수적으로 사용됩니다.
        """
        valid_moves = np.zeros(self.action_size, dtype=np.int8)
        for r in range(self.board_size):
            for c in range(self.board_size):
                if self._is_valid_place(r, c, self.current_player):
                    valid_moves[r * self.board_size + c] = 1
        
        # 첫 10수 동안은 착수 가능한 점이 남아 있으면 패스를 막는다.
        # 다만 합법 착수가 전혀 없으면 게임이 진행될 수 있도록 패스를 허용한다.
        valid_moves[self.pass_action] = int(
            self.step_count >= 10 or not np.any(valid_moves[:self.pass_action])
        )
        return valid_moves

    def step(self, action):
        """
        선택된 행동(0~81)을 실행하고 (다음 상태, 보상, 종료 여부, 정보)를 반환합니다.
        보상은 게임 종료 시 현재 턴 플레이어 기준 승(+1) / 패(-1)로 반환합니다.
        """
        if self.done:
            raise ValueError("이미 종료된 게임입니다. reset()을 호출하세요.")

        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"행동은 정수 인덱스여야 합니다: {action!r}")
        if not 0 <= action < self.action_size:
            raise ValueError(f"행동 인덱스가 범위를 벗어났습니다: {action}")

        opponent = -self.current_player

        # 1. 패스(Pass) 처리
        if action == self.pass_action:
            if not self.get_valid_moves()[self.pass_action]:
                raise ValueError("첫 10수 동안 합법 착수가 남아 있으면 패스할 수 없습니다.")
            self.consecutive_passes += 1
            self.ko_point = None
        else:
            r, c = divmod(action, self.board_size)
            if not self._is_valid_place(r, c, self.current_player):
                raise ValueError(f"유효하지 않은 착수입니다: ({r}, {c})")

            self.consecutive_passes = 0
            self.board[r, c] = self.current_player
            captured_stones = []

            # 인접한 상대 돌 따내기 실행
            for nr, nc in self._get_neighbors(r, c):
                if self.board[nr, nc] == opponent:
                    opp_group, opp_liberties = self._get_group_and_liberties(self.board, nr, nc)
                    if len(opp_liberties) == 0:
                        for gr, gc in opp_group:
                            self.board[gr, gc] = 0
                            captured_stones.append((gr, gc))

            # 단순 패는 한 점을 따내면서 새로 둔 돌이 한 돌짜리 그룹으로
            # 남고, 그 그룹의 활로가 잡힌 점 하나뿐인 경우에만 성립합니다.
            my_group, my_liberties = self._get_group_and_liberties(self.board, r, c)
            if (
                len(captured_stones) == 1
                and len(my_group) == 1
                and len(my_liberties) == 1
            ):
                self.ko_point = captured_stones[0]
            else:
                self.ko_point = None

        # 불법 수는 위에서 예외로 거부하므로, 유효한 행동만 수순에 반영합니다.
        self.step_count += 1

        # 2. 종료 조건 확인 (연속 2회 패스 또는 최대 수 도달)
        if self.consecutive_passes >= 2 or self.step_count >= self.max_steps:
            self.done = True
            self.winner = self._evaluate_winner()
            # 방금 수를 둔 플레이어 관점에서의 보상
            reward = float(self.winner * self.current_player)
            self.current_player = opponent
            margin = self.black_score - self.white_score
            return self.get_encoded_state(), reward, True, {
                "winner": self.winner,
                "black_score": self.black_score,
                "white_score": self.white_score,
                "score_difference": margin,
            }

        # 턴 교대
        self.current_player = opponent
        return self.get_encoded_state(), 0.0, False, {}

    def _evaluate_winner(self):
        """
        중국식 계가(Chinese Rules)로 승자를 판정합니다.
        점수 = 보드 위 살아있는 내 돌의 수 + 내 돌로만 둘러싸인 빈 영역(집)의 수
        """
        black_score = np.sum(self.board == 1)
        white_score = np.sum(self.board == -1) + self.komi

        visited = set()
        for r in range(self.board_size):
            for c in range(self.board_size):
                if self.board[r, c] == 0 and (r, c) not in visited:
                    # 빈 칸 영역 탐색 (BFS)
                    territory = []
                    borders = set()
                    queue = deque([(r, c)])
                    visited.add((r, c))

                    while queue:
                        curr_r, curr_c = queue.popleft()
                        territory.append((curr_r, curr_c))
                        for nr, nc in self._get_neighbors(curr_r, curr_c):
                            if self.board[nr, nc] == 0 and (nr, nc) not in visited:
                                visited.add((nr, nc))
                                queue.append((nr, nc))
                            elif self.board[nr, nc] != 0:
                                borders.add(self.board[nr, nc])

                    # 경계가 한쪽 색의 돌로만 둘러싸여 있다면 해당 플레이어의 집으로 인정
                    if borders == {1}:
                        black_score += len(territory)
                    elif borders == {-1}:
                        white_score += len(territory)

        self.black_score = float(black_score)
        self.white_score = float(white_score)

        if black_score > white_score:
            return 1
        elif white_score > black_score:
            return -1
        return 0

    def get_encoded_state(self):
        """
        신경망(CNN/ResNet) 입력용 3채널 텐서 (3, 9, 9)를 생성합니다.
        항상 '현재 턴 플레이어' 시점으로 정규화(Canonical Form)하여 학습 효율을 극대화합니다.
        - Channel 0: 현재 플레이어의 돌 위치 (1 또는 0)
        - Channel 1: 상대 플레이어의 돌 위치 (1 또는 0)
        - Channel 2: 현재 플레이어가 흑(1)이면 1, 백(-1)이면 0
        """
        state = np.zeros((3, self.board_size, self.board_size), dtype=np.float32)
        state[0] = (self.board == self.current_player).astype(np.float32)
        state[1] = (self.board == -self.current_player).astype(np.float32)
        state[2].fill(1.0 if self.current_player == 1 else 0.0)
        return state

    def render(self):
        """터미널에서 현재 바둑판 상태를 직관적으로 출력합니다."""
        symbols = {0: '.', 1: 'X', -1: 'O'}
        header = "   " + " ".join([f"{c:2d}" for c in range(self.board_size)])
        print(header)
        for r in range(self.board_size):
            row_str = " ".join([f" {symbols[self.board[r, c]]}" for c in range(self.board_size)])
            print(f"{r:2d} {row_str}")
        turn_str = "흑(X)" if self.current_player == 1 else "백(O)"
        print(f"수순: {self.step_count} | 다음 차례: {turn_str} | 패 금지점: {self.ko_point}\n")



