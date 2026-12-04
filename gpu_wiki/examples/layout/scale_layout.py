"""M=128, N=256, K=64, L=1. K-major VS16 SM103 scale atom, offsets in UE4M3 elements."""


def scale_offset(row, k):
    if row < 0 or not 0 <= k < 64:
        raise ValueError("this layout requires row >= 0 and 0 <= k < 64")
    tile, local = divmod(row, 128)
    # local = lane8 + 8 * quad4 + 32 * strip4
    lane8, quad4, strip4 = local % 8, (local // 8) % 4, local // 32
    return 512 * tile + 16 * lane8 + 128 * quad4 + 4 * strip4 + k // 16


def main():
    for side, rows in (("SFA", 128), ("SFB", 256)):
        offsets = {scale_offset(row, k) for row in range(rows) for k in range(64)}
        print(f"{side} logical={rows}x64 unique={len(offsets)} "
              f"offsets={min(offsets)}..{max(offsets)} storage={max(offsets) + 1} B")
    for row, k in ((0, 0), (0, 15), (0, 16), (1, 0), (128, 0)):
        print(f"({row},{k}) -> {scale_offset(row, k)}")


if __name__ == "__main__":
    main()
