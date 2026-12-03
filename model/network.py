import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    """ResNet의 핵심인 잔차 블록(Residual Block) - 기울기 소실을 방지하고 깊은 학습을 돕습니다."""
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual  # Skip Connection
        return F.relu(out)


class GoNet(nn.Module):
    """
    AlphaZero 스타일의 정책-가치 통합 신경망
    - 입력: (Batch, 3, 9, 9) 텐서 (내 돌, 상대 돌, 턴 정보)
    - 출력 1 (Policy): (Batch, 82) 각 행동(착수 위치 81개 + 패스 1개)의 확률 분포
    - 출력 2 (Value): (Batch, 1) 현재 국면의 승률 예측 (-1.0 ~ 1.0)
    """
    def __init__(self, board_size=9, num_channels=64, num_res_blocks=4):
        super(GoNet, self).__init__()
        self.board_size = board_size
        self.action_size = board_size * board_size + 1  # 82

        # 1. 초기 특징 추출 레이어 (Input: 3채널 -> Feature: num_channels채널)
        self.start_conv = nn.Conv2d(3, num_channels, kernel_size=3, padding=1, bias=False)
        self.start_bn = nn.BatchNorm2d(num_channels)

        # 2. 잔차 블록 (ResNet Backbone)
        self.res_blocks = nn.ModuleList([
            ResidualBlock(num_channels) for _ in range(num_res_blocks)
        ])

        # 3. 정책 헤드 (Policy Head: 어디에 둘 것인가?)
        self.policy_conv = nn.Conv2d(num_channels, 2, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * board_size * board_size, self.action_size)

        # 4. 가치 헤드 (Value Head: 이기고 있는가?)
        self.value_conv = nn.Conv2d(num_channels, 1, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(board_size * board_size, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # 공통 특징 추출 부문
        x = F.relu(self.start_bn(self.start_conv(x)))
        for block in self.res_blocks:
            x = block(x)

        # 정책(Policy) 출력 계산
        p = F.relu(self.policy_bn(self.policy_conv(x)))
        p = p.view(p.size(0), -1)  # Flatten
        policy_logits = self.policy_fc(p)  # Softmax는 보통 손실 함수(CrossEntropy)에서 처리하거나 추론 시 적용

        # 가치(Value) 출력 계산
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = v.view(v.size(0), -1)  # Flatten
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v))  # -1 (패배) ~ +1 (승리) 범위로 매핑

        return policy_logits, value


# ==========================================
# 신경망 모델 동작 검증 테스트 코드
# ==========================================
if __name__ == "__main__":
    # 뱃지 크기 1, 채널 3, 9x9 보드 가상 상태 생성
    dummy_state = torch.randn(1, 3, 9, 9)
    
    model = GoNet(board_size=9, num_channels=64, num_res_blocks=4)
    model.eval()
    
    with torch.no_grad():
        policy_logits, value = model(dummy_state)
        
    print(f"모델 생성 및 순전파 테스트 완료!")
    print(f"정책(Policy) 출력 크기: {policy_logits.shape} (기대값: torch.Size([1, 82]))")
    print(f"가치(Value) 출력 크기: {value.shape} (기대값: torch.Size([1, 1]))")
    print(f"현재 국면 예측 승률 값: {value.item():.4f}")