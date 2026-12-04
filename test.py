from train import AlphaZeroTrainer
trainer=AlphaZeroTrainer()
result=trainer.evaluate_vs_random(10,150)
print(result)