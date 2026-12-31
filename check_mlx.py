# check_mlx.py

import mlx.core as mx
import platform

print("Architecture:", platform.machine())
print("MLX version:", mx.__version__)
print("Default device:", mx.default_device())

# Test GPU computation
a = mx.random.normal((1024, 1024))
b = mx.random.normal((1024, 1024))

c = a @ b

# Force lazy computation to execute
mx.eval(c)

print("Matrix shape:", c.shape)
print("First value:", c[0, 0].item())

print("\nMLX test successful!")
