import math
import os
import queue
import re
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import torch

from env.go_env import GoEnv
from mcts.mcts import MCTS
from model.network import GoNet


class GoGUI:
    """마우스로 두는 9x9 바둑 GUI와 학습된 모델 대국 화면."""

    BOARD_SIZE = 9
    CANVAS_SIZE = 600
    BOARD_MARGIN = 42

    def __init__(self, root):
        self.root = root
        self.root.title("바둑 AI")
        self.root.minsize(860, 650)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.env = GoEnv(board_size=self.BOARD_SIZE)
        self.model = None
        self.mcts = None
        self.checkpoint_path = None
        self.last_move = None
        self.thinking = False
        self.generation = 0
        self.events = queue.Queue()

        self.human_color = tk.StringVar(value="black")
        self.simulations = tk.IntVar(value=150)
        self.checkpoint_var = tk.StringVar(value="checkpoint/latest.pth")
        self.status_var = tk.StringVar(value="체크포인트를 불러오는 중입니다.")
        self.turn_var = tk.StringVar()

        self._build_ui()

        default_path = self.checkpoint_var.get()
        if os.path.isfile(default_path):
            self.load_checkpoint(default_path, show_error=False)
        else:
            self.status_var.set("학습된 체크포인트를 선택해 불러오세요.")

        self.new_game()
        self.root.after(100, self._poll_ai_events)

    def _build_ui(self):
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(
            outer,
            width=self.CANVAS_SIZE,
            height=self.CANVAS_SIZE,
            background="#d9a653",
            highlightthickness=0,
        )
        self.canvas.pack(side="left", padx=(0, 18))
        self.canvas.bind("<Button-1>", self._on_board_click)

        panel = ttk.Frame(outer, width=250)
        panel.pack(side="left", fill="both", expand=True)
        panel.pack_propagate(False)

        ttk.Label(panel, text="9×9 바둑 AI", font=("맑은 고딕", 18, "bold")).pack(anchor="w")
        ttk.Label(panel, textvariable=self.turn_var, font=("맑은 고딕", 12, "bold")).pack(
            anchor="w", pady=(12, 4)
        )
        ttk.Label(
            panel,
            textvariable=self.status_var,
            wraplength=245,
            justify="left",
        ).pack(anchor="w", pady=(0, 14))

        ttk.Separator(panel).pack(fill="x", pady=8)
        ttk.Label(panel, text="체크포인트").pack(anchor="w")
        checkpoint_row = ttk.Frame(panel)
        checkpoint_row.pack(fill="x", pady=5)
        self.checkpoint_entry = ttk.Entry(checkpoint_row, textvariable=self.checkpoint_var)
        self.checkpoint_entry.pack(side="left", fill="x", expand=True)
        self.browse_button = ttk.Button(checkpoint_row, text="찾기", width=5, command=self._browse_checkpoint)
        self.browse_button.pack(side="left", padx=(5, 0))
        self.load_button = ttk.Button(panel, text="체크포인트 불러오기", command=self._load_selected_checkpoint)
        self.load_button.pack(fill="x", pady=(0, 12))

        ttk.Label(panel, text="AI 탐색 횟수").pack(anchor="w")
        ttk.Spinbox(panel, from_=1, to=2000, textvariable=self.simulations, width=10).pack(
            anchor="w", pady=(4, 12)
        )

        ttk.Label(panel, text="사람이 둘 색").pack(anchor="w")
        ttk.Radiobutton(
            panel, text="흑 (먼저 둠)", variable=self.human_color, value="black"
        ).pack(anchor="w")
        ttk.Radiobutton(
            panel, text="백", variable=self.human_color, value="white"
        ).pack(anchor="w", pady=(0, 10))

        self.new_game_button = ttk.Button(panel, text="새 대국", command=self.new_game)
        self.new_game_button.pack(fill="x", pady=3)
        self.pass_button = ttk.Button(panel, text="패스", command=self._human_pass)
        self.pass_button.pack(fill="x", pady=3)

        ttk.Separator(panel).pack(fill="x", pady=12)
        ttk.Label(
            panel,
            text="바둑판 교차점을 클릭해 착수합니다. AI가 생각하는 동안에도 창은 응답합니다.",
            wraplength=245,
            justify="left",
        ).pack(anchor="w")

        self._draw_board()
        self._update_turn_label()

    def _draw_board(self):
        self.canvas.delete("all")
        margin = self.BOARD_MARGIN
        spacing = (self.CANVAS_SIZE - 2 * margin) / (self.BOARD_SIZE - 1)
        far = self.CANVAS_SIZE - margin

        for index in range(self.BOARD_SIZE):
            position = margin + index * spacing
            self.canvas.create_line(margin, position, far, position, fill="#382410", width=1)
            self.canvas.create_line(position, margin, position, far, fill="#382410", width=1)

        star_indices = (2, 4, 6)
        for row in star_indices:
            for col in star_indices:
                if (row, col) in ((4, 2), (4, 4), (4, 6), (2, 4), (6, 4)):
                    x = margin + col * spacing
                    y = margin + row * spacing
                    radius = 3
                    self.canvas.create_oval(
                        x - radius, y - radius, x + radius, y + radius,
                        fill="#382410", outline="#382410",
                    )

        for row in range(self.BOARD_SIZE):
            for col in range(self.BOARD_SIZE):
                color = int(self.env.board[row, col])
                if color == 0:
                    continue
                x = margin + col * spacing
                y = margin + row * spacing
                radius = spacing * 0.43
                fill = "#171717" if color == 1 else "#f6f3e9"
                outline = "#080808" if color == 1 else "#77736b"
                self.canvas.create_oval(
                    x - radius, y - radius, x + radius, y + radius,
                    fill=fill, outline=outline, width=1,
                )

        if self.last_move is not None:
            row, col = self.last_move
            x = margin + col * spacing
            y = margin + row * spacing
            marker_color = "white" if self.env.board[row, col] == 1 else "black"
            radius = 5
            self.canvas.create_oval(
                x - radius, y - radius, x + radius, y + radius,
                outline=marker_color, width=2,
            )

    def _update_turn_label(self):
        if self.env.done:
            self.turn_var.set("대국 종료")
        else:
            color = "흑" if self.env.current_player == 1 else "백"
            self.turn_var.set(f"현재 차례: {color}")

    def _human_player(self):
        return 1 if self.human_color.get() == "black" else -1

    def _on_board_click(self, event):
        if self.env.done or self.thinking or self.env.current_player != self._human_player():
            return

        margin = self.BOARD_MARGIN
        spacing = (self.CANVAS_SIZE - 2 * margin) / (self.BOARD_SIZE - 1)
        col = round((event.x - margin) / spacing)
        row = round((event.y - margin) / spacing)
        if not (0 <= row < self.BOARD_SIZE and 0 <= col < self.BOARD_SIZE):
            return

        x = margin + col * spacing
        y = margin + row * spacing
        if abs(event.x - x) > spacing * 0.42 or abs(event.y - y) > spacing * 0.42:
            return

        action = row * self.BOARD_SIZE + col
        if self.env.get_valid_moves()[action] == 0:
            self.status_var.set("그 위치에는 둘 수 없습니다.")
            return
        self._play_action(action)

    def _human_pass(self):
        if not self.env.done and not self.thinking and self.env.current_player == self._human_player():
            self._play_action(self.env.pass_action)

    def _play_action(self, action):
        if action != self.env.pass_action:
            self.last_move = divmod(action, self.BOARD_SIZE)
        else:
            self.last_move = None

        _, _, done, info = self.env.step(action)
        self._draw_board()
        self._update_turn_label()

        if done:
            winner = info.get("winner", 0)
            if winner == 0:
                result = "무승부입니다."
            elif winner == self._human_player():
                result = "사람이 이겼습니다."
            else:
                result = "AI가 이겼습니다."
            black_score = info.get("black_score", self.env.black_score)
            white_score = info.get("white_score", self.env.white_score)
            margin = info.get("score_difference", black_score - white_score)
            leader = "흑" if margin > 0 else "백" if margin < 0 else "동점"
            result += (
                f"\n최종 점수: 흑 {black_score:.1f} - 백 {white_score:.1f}"
                f"\n점수 차: {abs(margin):.1f}점 ({leader})"
            )
            self.status_var.set(result)
            return

        if self.env.current_player == self._human_player():
            self.status_var.set("착수할 교차점을 클릭하세요.")
        else:
            self._start_ai_turn()

    def _start_ai_turn(self):
        if self.model is None:
            self.status_var.set("먼저 학습된 체크포인트를 불러오세요.")
            return

        try:
            num_simulations = int(self.simulations.get())
            if num_simulations <= 0:
                raise ValueError
        except (ValueError, tk.TclError):
            self.status_var.set("탐색 횟수는 1 이상의 정수여야 합니다.")
            return

        self.thinking = True
        self._set_busy(True)
        self.status_var.set("AI가 생각하고 있습니다…")
        generation = self.generation
        env_snapshot = self.env.clone()
        mcts = MCTS(self.model, c_puct=1.414, num_simulations=num_simulations)

        def worker():
            try:
                _, action = mcts.get_action_prob(env_snapshot, temperature=1.0)
                self.events.put((generation, "action", action))
            except Exception as exc:  # 전달해 UI 스레드에서 표시
                self.events.put((generation, "error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_ai_events(self):
        try:
            while True:
                generation, event_type, payload = self.events.get_nowait()
                if generation != self.generation:
                    continue
                self.thinking = False
                self._set_busy(False)
                if event_type == "action":
                    self._play_action(int(payload))
                else:
                    self.status_var.set(f"AI 계산 오류: {payload}")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_ai_events)

    def _set_busy(self, busy):
        state = "disabled" if busy else "normal"
        self.pass_button.configure(state=state)
        self.new_game_button.configure(state="normal")
        self.load_button.configure(state=state)
        self.browse_button.configure(state=state)
        self.checkpoint_entry.configure(state=state)

    def new_game(self):
        self.generation += 1
        self.thinking = False
        self._set_busy(False)
        self.env.reset()
        self.last_move = None
        self._draw_board()
        self._update_turn_label()
        if self.model is None:
            self.status_var.set("대국하려면 학습된 체크포인트를 먼저 불러오세요.")
        else:
            self.status_var.set("착수할 교차점을 클릭하세요.")
        if self.env.current_player != self._human_player():
            self._start_ai_turn()

    def _browse_checkpoint(self):
        path = filedialog.askopenfilename(
            title="체크포인트 선택",
            initialdir="checkpoint" if os.path.isdir("checkpoint") else ".",
            filetypes=(("PyTorch 체크포인트", "*.pth *.pt"), ("모든 파일", "*.*")),
        )
        if path:
            self.checkpoint_var.set(path)

    def _load_selected_checkpoint(self):
        self.load_checkpoint(self.checkpoint_var.get().strip(), show_error=True)

    def load_checkpoint(self, path, show_error=True):
        if not path or not os.path.isfile(path):
            message = f"체크포인트 파일을 찾을 수 없습니다:\n{path}"
            self.status_var.set(message.replace("\n", " "))
            if show_error:
                messagebox.showerror("체크포인트 오류", message)
            return False

        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=True)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
                metadata = checkpoint
            elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
                metadata = checkpoint
            else:
                state_dict = checkpoint
                metadata = {}

            board_size = int(metadata.get("board_size", round(math.sqrt(
                state_dict["value_fc1.weight"].shape[1]
            ))))
            num_channels = int(metadata.get("num_channels", state_dict["start_conv.weight"].shape[0]))
            block_indices = {
                int(match.group(1))
                for key in state_dict
                if (match := re.match(r"res_blocks\.(\d+)\.", key))
            }
            inferred_blocks = max(block_indices, default=-1) + 1
            num_res_blocks = int(metadata.get("num_res_blocks", inferred_blocks))

            if board_size != self.BOARD_SIZE:
                raise ValueError(f"이 GUI는 9x9 전용입니다. 체크포인트 보드 크기: {board_size}x{board_size}")

            model = GoNet(
                board_size=board_size,
                num_channels=num_channels,
                num_res_blocks=num_res_blocks,
            ).to(self.device)
            model.load_state_dict(state_dict)
            model.eval()
        except Exception as exc:
            self.status_var.set(f"체크포인트를 불러오지 못했습니다: {exc}")
            if show_error:
                messagebox.showerror("체크포인트 오류", str(exc))
            return False

        self.model = model
        self.checkpoint_path = path
        self.generation += 1
        self.checkpoint_var.set(path)
        self.status_var.set(f"체크포인트 준비 완료: {os.path.basename(path)}")
        self.new_game()
        return True


def main():
    root = tk.Tk()
    GoGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
