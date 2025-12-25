import cuda.tile as ct
import torch
import math

@ct.kernel
def vector_addition_kernel(a, b, c, TILE_SIZE: ct.Constant[int]):
    tile_id = ct.bid(0)

    a_tile = ct.load(a, index=(tile_id,), shape=(TILE_SIZE,))
    b_tile = ct.load(b, index=(tile_id,), shape=(TILE_SIZE,))
    c_tile = a_tile + b_tile

    ct.store(c, index=(tile_id,), tile=c_tile)

if __name__ == "__main__":
    SIZE = 1_00_000
    TILE_SIZE = ct.Constant[int](min(1024, 2**math.ceil(math.log2(SIZE))))

    a = torch.randn(SIZE, dtype=torch.float16, device="cuda")
    b = torch.randn(SIZE, dtype=torch.float16, device="cuda")
    c = torch.zeros_like(a)

    print(f"Before:\na = {a}\n\nb = {b}\n\nc = {c}\n\n")
    grid = (math.ceil(SIZE / TILE_SIZE), 1, 1)
    ct.launch(torch.cuda.current_stream(), grid, vector_addition_kernel, (a, b, c, TILE_SIZE))
    print(f"After:\na = {a}\n\nb = {b}\n\nc = {c}\n\n")
    
