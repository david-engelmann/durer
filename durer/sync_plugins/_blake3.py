"""Standard BLAKE3 implementation (uses `blake3` package if available, else exact pure-Python)."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

try:
    import blake3 as _c_blake3  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - covered in pure-Python environments
    _c_blake3 = None

OUT_LEN = 32
BLOCK_LEN = 64
CHUNK_LEN = 1024

CHUNK_START = 1 << 0
CHUNK_END = 1 << 1
PARENT = 1 << 2
ROOT = 1 << 3

IV = (
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
)

MSG_PERMUTATION = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
MASK32 = 0xFFFFFFFF


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & MASK32


def _g(state: list[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    state[a] = (state[a] + state[b] + mx) & MASK32
    state[d] = _rotr32(state[d] ^ state[a], 16)
    state[c] = (state[c] + state[d]) & MASK32
    state[b] = _rotr32(state[b] ^ state[c], 12)
    state[a] = (state[a] + state[b] + my) & MASK32
    state[d] = _rotr32(state[d] ^ state[a], 8)
    state[c] = (state[c] + state[d]) & MASK32
    state[b] = _rotr32(state[b] ^ state[c], 7)


def _round_fn(state: list[int], m: list[int]) -> None:
    _g(state, 0, 4, 8, 12, m[0], m[1])
    _g(state, 1, 5, 9, 13, m[2], m[3])
    _g(state, 2, 6, 10, 14, m[4], m[5])
    _g(state, 3, 7, 11, 15, m[6], m[7])
    _g(state, 0, 5, 10, 15, m[8], m[9])
    _g(state, 1, 6, 11, 12, m[10], m[11])
    _g(state, 2, 7, 8, 13, m[12], m[13])
    _g(state, 3, 4, 9, 14, m[14], m[15])


def _permute(m: list[int]) -> list[int]:
    return [m[i] for i in MSG_PERMUTATION]


def _compress(
    chaining_value: list[int],
    block_words: list[int],
    counter: int,
    block_len: int,
    flags: int,
) -> list[int]:
    state = [
        chaining_value[0],
        chaining_value[1],
        chaining_value[2],
        chaining_value[3],
        chaining_value[4],
        chaining_value[5],
        chaining_value[6],
        chaining_value[7],
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        counter & MASK32,
        (counter >> 32) & MASK32,
        block_len,
        flags,
    ]
    m = list(block_words)
    for round_idx in range(7):
        _round_fn(state, m)
        if round_idx < 6:
            m = _permute(m)
    for i in range(8):
        state[i] ^= state[i + 8]
        state[i + 8] ^= chaining_value[i]
    return state


def _words_from_bytes(buf: bytes) -> list[int]:
    padded = buf.ljust(BLOCK_LEN, b"\x00")
    return list(struct.unpack("<16I", padded))


def _first_8_words_bytes(words: list[int]) -> bytes:
    return struct.pack("<8I", *words[:8])


@dataclass
class _Output:
    input_chaining_value: list[int]
    block_words: list[int]
    counter: int
    block_len: int
    flags: int

    def chaining_value(self) -> list[int]:
        return _compress(
            self.input_chaining_value,
            self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        )[:8]

    def root_bytes(self) -> bytes:
        words = _compress(
            self.input_chaining_value,
            self.block_words,
            0,
            self.block_len,
            self.flags | ROOT,
        )
        return _first_8_words_bytes(words)


@dataclass
class _ChunkState:
    chaining_value: list[int]
    chunk_counter: int
    flags: int = 0
    block: bytearray = field(default_factory=bytearray)
    blocks_compressed: int = 0

    def len(self) -> int:
        return BLOCK_LEN * self.blocks_compressed + len(self.block)

    def start_flag(self) -> int:
        return CHUNK_START if self.blocks_compressed == 0 else 0

    def update(self, data: memoryview) -> None:
        pos = 0
        while pos < len(data):
            if len(self.block) == BLOCK_LEN:
                block_words = _words_from_bytes(bytes(self.block))
                self.chaining_value = _compress(
                    self.chaining_value,
                    block_words,
                    self.chunk_counter,
                    BLOCK_LEN,
                    self.flags | self.start_flag(),
                )[:8]
                self.blocks_compressed += 1
                self.block.clear()
            take = min(BLOCK_LEN - len(self.block), len(data) - pos)
            self.block.extend(data[pos : pos + take])
            pos += take

    def output(self) -> _Output:
        block_words = _words_from_bytes(bytes(self.block))
        return _Output(
            input_chaining_value=list(self.chaining_value),
            block_words=block_words,
            counter=self.chunk_counter,
            block_len=len(self.block),
            flags=self.flags | self.start_flag() | CHUNK_END,
        )


def _parent_output(left_cv: list[int], right_cv: list[int]) -> _Output:
    return _Output(
        input_chaining_value=list(IV),
        block_words=left_cv + right_cv,
        counter=0,
        block_len=BLOCK_LEN,
        flags=PARENT,
    )


def _pure_blake3_digest(data: bytes) -> bytes:
    chunk_state = _ChunkState(chaining_value=list(IV), chunk_counter=0)
    cv_stack: list[list[int]] = []

    mv = memoryview(data)
    pos = 0
    while pos < len(mv):
        if chunk_state.len() == CHUNK_LEN:
            chunk_cv = chunk_state.output().chaining_value()
            total_chunks = chunk_state.chunk_counter + 1
            new_cv = chunk_cv
            c = total_chunks
            while c & 1 == 0:
                left = cv_stack.pop()
                new_cv = _parent_output(left, new_cv).chaining_value()
                c >>= 1
            cv_stack.append(new_cv)
            chunk_state = _ChunkState(chaining_value=list(IV), chunk_counter=total_chunks)

        take = min(CHUNK_LEN - chunk_state.len(), len(mv) - pos)
        chunk_state.update(mv[pos : pos + take])
        pos += take

    output = chunk_state.output()
    while cv_stack:
        left = cv_stack.pop()
        output = _parent_output(left, output.chaining_value())
    return output.root_bytes()


def blake3_digest(data: bytes) -> bytes:
    """Return the 32-byte standard BLAKE3 digest of `data`."""
    if _c_blake3 is not None:
        return _c_blake3.blake3(data).digest()
    return _pure_blake3_digest(data)


def blake3_hex(data: bytes) -> str:
    """Return the 64-character lowercase hexadecimal BLAKE3 digest of `data`."""
    return blake3_digest(data).hex()
