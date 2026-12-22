import torch

print("Версия PyTorch:", torch.__version__)

print("MPS собран:", torch.backends.mps.is_built())
print("MPS доступен:", torch.backends.mps.is_available())

if torch.backends.mps.is_available():
    device = torch.device("mps")

    x = torch.ones(3, device=device)
    y = x * 2

    print("Устройство:", device)
    print("Результат вычисления:", y)

else:
    print("Графическое ускорение недоступно")
