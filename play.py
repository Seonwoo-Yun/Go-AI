import torch
import numpy as np
import os

from env.go_env import GoEnv
from model.network import GoNet
from mcts.mcts import MCTS

def play_game(checkpoint_path="checkpoint/latest.pth", num_simulations=100):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"사용 중인 장치: {device}")

    # 환경 및 모델 초기화 (※ 학습할 때 사용했던 채널 및 블록 수와 동일해야 합니다)
    env = GoEnv(board_size=9)
    model = GoNet(board_size=9, num_channels=32, num_res_blocks=2).to(device)

    # 학습된 가중치 불러오기
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"체크포인트 로드 성공: {checkpoint_path}")
    else:
        print(f"경고: 체크포인트 파일({checkpoint_path})을 찾을 수 없습니다. 랜덤 가중치로 진행합니다.")

    model.eval()
    
    # 실전 대국용 MCTS 생성 (탐색 횟수가 많을수록 AI가 더 깊게 읽고 강해집니다)
    mcts = MCTS(model, c_puct=1.414, num_simulations=num_simulations)

    # 플레이어 색상 선택
    print("\n" + "="*30)
    print(" 9x9 바둑 AI 대국 프로그램")
    print("="*30)
    choice = input("어떤 돌을 잡으시겠습니까? (1: 흑/선공, 2: 백/후공): ").strip()
    human_player = 1 if choice != "2" else -1

    env.reset()
    env.render()

    while not env.done:
        if env.current_player == human_player:
            # --- 인간 턴 ---
            valid_moves = env.get_valid_moves()
            while True:
                user_input = input("착수할 좌표를 입력하세요 (예: 행 열, 패스하려면 'p'): ").strip()
                if user_input.lower() == 'p':
                    action = env.pass_action
                    break
                
                try:
                    parts = user_input.split()
                    if len(parts) != 2:
                        raise ValueError
                    r, c = int(parts[0]), int(parts[1])
                    
                    if not (0 <= r < env.board_size and 0 <= c < env.board_size):
                        print("보드 범위를 벗어났습니다. (0~8 사이 입력)")
                        continue

                    action = r * env.board_size + c

                    if valid_moves[action] == 1:
                        break
                    else:
                        print("유효하지 않은 착수입니다. (이미 돌이 있거나 자충수/패 위치)")
                except (ValueError, IndexError):
                    print("잘못된 형식입니다. 예: '3 4' 형태로 입력하거나 패스는 'p'를 입력하세요.")
        else:
            # --- AI 턴 ---
            print("AI가 생각 중입니다...")
            # 실전 대국이므로 temperature를 낮게 주어(0.1) 가장 확률 높은 최선의 수 선택
            _, action = mcts.get_action_prob(env, temperature=0.1)
            
            if action == env.pass_action:
                print("AI가 패스(Pass)했습니다.")
            else:
                r, c = divmod(action, env.board_size)
                print(f"🤖 AI 착수 위치: 행 {r}, 열 {c}")

        _, _, done, info = env.step(action)
        env.render()

    print("=" * 30)
    print(" 게임이 종료되었습니다!")
    winner = info.get("winner", 0)
    if winner == 1:
        print("결과: 흑(Black) 승리!")
    elif winner == -1:
        print("결과: 백(White) 승리!")
    else:
        print("결과: 무승부 (Draw)")
    black_score = info.get("black_score", env.black_score)
    white_score = info.get("white_score", env.white_score)
    margin = info.get("score_difference", black_score - white_score)
    print(f"최종 점수: 흑 {black_score:.1f}점 - 백 {white_score:.1f}점")
    if margin > 0:
        print(f"점수 차: 흑이 {margin:.1f}점 앞섬")
    elif margin < 0:
        print(f"점수 차: 백이 {-margin:.1f}점 앞섬")
    else:
        print("점수 차: 0점 (동점)")
    print("=" * 30)

if __name__ == "__main__":
    # 학습시킨 최종 체크포인트 파일 경로 지정
    play_game(checkpoint_path="checkpoint/latest.pth", num_simulations=150)
