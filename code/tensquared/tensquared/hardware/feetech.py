"""Minimal driver for Feetech STS3215 serial-bus servos (the motors in the SO-100/SO-101 arms).

Protocol (same packet layout as Dynamixel 1.0, little-endian data):
    instruction: FF FF ID LEN INST P1..Pn CHK      LEN = n + 2
    status:      FF FF ID LEN ERR  P1..Pn CHK
    CHK = ~(ID + LEN + INST/ERR + sum(P)) & 0xFF

Only what the platform needs: ping, read/write registers, and sync read/write of
positions. Talks to anything with pyserial's read/write interface, so tests can plug in
`FakeServoPort` instead of a real USB adapter.

Not tested against physical servos yet; see docs/so101.md.
"""
from __future__ import annotations

import time
from typing import Iterable, Protocol

PING, READ, WRITE, SYNC_READ, SYNC_WRITE = 0x01, 0x02, 0x03, 0x82, 0x83
BROADCAST = 0xFE

# STS3215 control table (address, size)
ID = (5, 1)
MIN_ANGLE_LIMIT = (9, 2)
MAX_ANGLE_LIMIT = (11, 2)
MAX_TORQUE_LIMIT = (16, 2)
P_COEFFICIENT = (21, 1)
D_COEFFICIENT = (22, 1)
I_COEFFICIENT = (23, 1)
PROTECTION_CURRENT = (28, 2)
HOMING_OFFSET = (31, 2)
OPERATING_MODE = (33, 1)
OVERLOAD_TORQUE = (36, 1)
TORQUE_ENABLE = (40, 1)
ACCELERATION = (41, 1)
GOAL_POSITION = (42, 2)
GOAL_TIME = (44, 2)
GOAL_VELOCITY = (46, 2)
LOCK = (55, 1)
PRESENT_POSITION = (56, 2)
PRESENT_VELOCITY = (58, 2)
PRESENT_LOAD = (60, 2)
PRESENT_VOLTAGE = (62, 1)
PRESENT_TEMPERATURE = (63, 1)
MOVING = (66, 1)
PRESENT_CURRENT = (69, 2)

RESOLUTION = 4096          # ticks per revolution
BAUDRATE = 1_000_000


class Port(Protocol):
    def write(self, data: bytes) -> int: ...
    def read(self, n: int) -> bytes: ...
    def reset_input_buffer(self) -> None: ...
    def close(self) -> None: ...


class FeetechError(RuntimeError):
    pass


def checksum(body: Iterable[int]) -> int:
    return (~sum(body)) & 0xFF


def packet(servo_id: int, inst: int, params: bytes = b"") -> bytes:
    body = [servo_id, len(params) + 2, inst, *params]
    return bytes([0xFF, 0xFF, *body, checksum(body)])


def encode(value: int, size: int) -> bytes:
    """Little-endian, sign-magnitude for negatives (bit 15 / bit 7), as the STS series uses."""
    if value < 0:
        value = (-value) | (1 << (8 * size - 1))
    return int(value).to_bytes(size, "little")


def decode(data: bytes, signed: bool = True) -> int:
    v = int.from_bytes(data, "little")
    sign_bit = 1 << (8 * len(data) - 1)
    if signed and len(data) == 2 and v & sign_bit:
        return -(v & (sign_bit - 1))
    return v


class Bus:
    """A chain of servos on one serial port."""

    def __init__(self, port: str | Port, baudrate: int = BAUDRATE, timeout: float = 0.02):
        if isinstance(port, str):
            import serial                                   # pyserial
            self.port: Port = serial.Serial(port, baudrate=baudrate, timeout=timeout)
        else:
            self.port = port
        self.timeout = timeout

    def close(self):
        self.port.close()

    # ---------------------------------------------------------------- low level
    def _read_status(self, expect_id: int | None, n_params: int) -> tuple[int, int, bytes]:
        deadline = time.monotonic() + max(self.timeout * 5, 0.05)
        buf = b""
        while time.monotonic() < deadline:
            buf += self.port.read(max(1, 6 + n_params - len(buf)))
            i = buf.find(b"\xff\xff")
            if i < 0:
                buf = buf[-1:]
                continue
            buf = buf[i:]
            if len(buf) < 4:
                continue
            sid, length = buf[2], buf[3]
            total = 4 + length
            while len(buf) < total and time.monotonic() < deadline:
                buf += self.port.read(total - len(buf))
            if len(buf) < total:
                break
            body = buf[2:total - 1]
            if checksum(body) != buf[total - 1]:
                raise FeetechError(f"checksum error from servo {sid}")
            if expect_id is not None and sid != expect_id:
                buf = buf[total:]
                continue
            err, params = buf[4], buf[5:total - 1]
            return sid, err, params
        raise FeetechError(f"no reply from servo {expect_id}")

    def _txrx(self, servo_id: int, inst: int, params: bytes, n_reply: int) -> bytes:
        self.port.reset_input_buffer()
        self.port.write(packet(servo_id, inst, params))
        _, err, data = self._read_status(servo_id, n_reply)
        if err & 0x7F:
            raise FeetechError(f"servo {servo_id} reported error 0x{err:02x}")
        return data

    # ---------------------------------------------------------------- commands
    def ping(self, servo_id: int) -> bool:
        try:
            self._txrx(servo_id, PING, b"", 0)
            return True
        except FeetechError:
            return False

    def scan(self, ids: Iterable[int] = range(1, 11)) -> list[int]:
        return [i for i in ids if self.ping(i)]

    def read(self, servo_id: int, reg: tuple[int, int], signed: bool = True) -> int:
        addr, size = reg
        return decode(self._txrx(servo_id, READ, bytes([addr, size]), size), signed)

    def write(self, servo_id: int, reg: tuple[int, int], value: int):
        addr, size = reg
        self._txrx(servo_id, WRITE, bytes([addr]) + encode(value, size), 0)

    def sync_write(self, reg: tuple[int, int], values: dict[int, int]):
        addr, size = reg
        params = bytes([addr, size]) + b"".join(bytes([i]) + encode(v, size) for i, v in values.items())
        self.port.write(packet(BROADCAST, SYNC_WRITE, params))    # broadcast: no reply

    def sync_read(self, reg: tuple[int, int], ids: list[int], signed: bool = True) -> dict[int, int]:
        addr, size = reg
        self.port.reset_input_buffer()
        self.port.write(packet(BROADCAST, SYNC_READ, bytes([addr, size, *ids])))
        out = {}
        for i in ids:
            sid, err, data = self._read_status(i, size)
            out[sid] = decode(data, signed)
        return out

    # ---------------------------------------------------------------- helpers
    def torque(self, ids: list[int], on: bool):
        self.sync_write(TORQUE_ENABLE, {i: int(on) for i in ids})

    def positions(self, ids: list[int]) -> dict[int, int]:
        return self.sync_read(PRESENT_POSITION, ids)

    def goto(self, targets: dict[int, int]):
        self.sync_write(GOAL_POSITION, targets)


class FakeServoPort:
    """In-memory stand-in for a USB serial adapter with STS3215 servos on it (for tests).

    Servos jump to their goal position when torque is on; with torque off their position
    can be set from the test (as if moved by hand) via `.servos[id][56]`.
    """

    def __init__(self, ids: Iterable[int] = range(1, 7), start: int = 2048):
        self.servos: dict[int, dict[int, int]] = {i: {PRESENT_POSITION[0]: start, GOAL_POSITION[0]: start,
                                                      TORQUE_ENABLE[0]: 0, ID[0]: i} for i in ids}
        self._out = b""
        self.writes = 0

    # serial-like interface
    def reset_input_buffer(self):
        self._out = b""

    def close(self):
        pass

    def read(self, n: int) -> bytes:
        chunk, self._out = self._out[:n], self._out[n:]
        return chunk

    def write(self, data: bytes) -> int:
        self.writes += 1
        assert data[:2] == b"\xff\xff"
        sid, length, inst = data[2], data[3], data[4]
        params = data[5:4 + length - 1]
        assert checksum(data[2:-1]) == data[-1], "bad checksum"
        if inst == PING and sid in self.servos:
            self._reply(sid, b"")
        elif inst == READ and sid in self.servos:
            addr, size = params[0], params[1]
            self._reply(sid, self._get(sid, addr, size))
        elif inst == WRITE and sid in self.servos:
            self._set(sid, params[0], params[1:])
            self._reply(sid, b"")
        elif inst == SYNC_WRITE:
            addr, size = params[0], params[1]
            rest = params[2:]
            for k in range(0, len(rest), size + 1):
                if rest[k] in self.servos:
                    self._set(rest[k], addr, rest[k + 1:k + 1 + size])
        elif inst == SYNC_READ:
            addr, size = params[0], params[1]
            for i in params[2:]:
                if i in self.servos:
                    self._reply(i, self._get(i, addr, size))
        return len(data)

    def _get(self, sid: int, addr: int, size: int) -> bytes:
        v = self.servos[sid].get(addr, 0)
        return encode(v, size) if size == 2 else bytes([v & 0xFF])

    def _set(self, sid: int, addr: int, data: bytes):
        self.servos[sid][addr] = decode(bytes(data)) if len(data) == 2 else data[0]
        s = self.servos[sid]
        if addr == GOAL_POSITION[0] and s.get(TORQUE_ENABLE[0]):
            s[PRESENT_POSITION[0]] = s[GOAL_POSITION[0]]

    def _reply(self, sid: int, params: bytes):
        body = [sid, len(params) + 2, 0, *params]
        self._out += bytes([0xFF, 0xFF, *body, checksum(body)])
