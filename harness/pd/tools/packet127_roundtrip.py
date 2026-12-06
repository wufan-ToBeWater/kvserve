"""离线往返测试：libpd-packet-copy.so 的 pd_copy_packets（pack/unpack）。

在容器内跑（需要 libgalaxyhip/HIP）：
  docker exec -e PYTHONPATH=/kvserve kvserve-qwen-prefill python3 /kvserve/harness/pd/tools/packet127_roundtrip.py
"""
import ctypes as C
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]          # .../kvserve
NATIVE = ROOT / "kvserve" / "codec" / "pd" / "native" / "packet127"


def load(name="libpd-packet-copy.so"):
    lib = C.CDLL(str(NATIVE / name))
    fn = lib.pd_copy_packets
    P, I = C.c_void_p, C.c_int64
    fn.argtypes = [P, P, P, I, I, I, I, P]
    fn.restype = C.c_int
    return fn


def main() -> int:
    if not torch.cuda.is_available():
        print("SKIP: 无 CUDA/HCU")
        return 0
    capacity = int(os.environ.get("CAPACITY", "16384"))   # 1205 的 CAPACITY 由 profile 决定，这里先自定
    pages = 4
    torch.cuda.set_device(0)
    print("native:", NATIVE, "capacity:", capacity)
    fn = load()

    # 每页 packet 长度各不相同（15864..capacity 的合法区间内），填随机字节
    import random
    random.seed(7)
    lengths = sorted(random.randint(max(1, capacity // 8), capacity) for _ in range(pages))
    src = torch.zeros((pages, capacity), dtype=torch.uint8, device="cuda")
    for i, n in enumerate(lengths):
        src[i, :n] = torch.randint(0, 255, (n,), dtype=torch.uint8, device="cuda")
    offs, at = [], 0
    for n in lengths:
        offs.append(at)
        at += n
    frame = torch.zeros(at, dtype=torch.uint8, device="cuda")

    host = torch.empty((pages, 2), dtype=torch.int64, pin_memory=True)
    for i in range(pages):
        host[i, 0] = lengths[i]
        host[i, 1] = offs[i]
    desc = host.data_ptr()

    stream = torch.cuda.current_stream().cuda_stream
    rc = fn(src.data_ptr(), frame.data_ptr(), desc, pages, capacity, max(lengths), 0, stream)
    torch.cuda.synchronize()
    if rc != 0:
        print("PACK_FAIL rc=", rc)
        return 1
    ok = all(torch.equal(frame[offs[i]:offs[i] + lengths[i]], src[i, :lengths[i]]) for i in range(pages))
    print("pack ok:", ok, "wire bytes:", at, "lengths:", lengths)

    back = torch.zeros((pages, capacity), dtype=torch.uint8, device="cuda")
    rc = fn(frame.data_ptr(), back.data_ptr(), desc, pages, capacity, max(lengths), 1, stream)
    torch.cuda.synchronize()
    if rc != 0:
        print("UNPACK_FAIL rc=", rc)
        return 1
    ok2 = all(torch.equal(back[i, :lengths[i]], src[i, :lengths[i]]) for i in range(pages))
    print("roundtrip ok:", ok2)
    print("RESULT:", "PASS" if (ok and ok2) else "FAIL")
    return 0 if (ok and ok2) else 1


if __name__ == "__main__":
    raise SystemExit(main())
