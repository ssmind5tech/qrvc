"""Tests for the board kit (tools/board): XMODEM upload, the vegamon loader, and qrvc on the board flow.

The loader tests run vegamon in QEMU ('qemu-sim', same 250 KB budget as an ARIES board).
They skip when QEMU, a RISC-V GCC or pyserial is missing.
"""
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "board"))
sys.path.insert(0, str(ROOT / "tools"))

serial = pytest.importorskip("serial")
import vega_board as vb  # noqa: E402

CROSS = next((p for p in vb.CROSS_CANDIDATES if shutil.which(p + "gcc")), None)
HAVE_QEMU = shutil.which("qemu-system-riscv32") is not None
needs_sim = pytest.mark.skipif(not (CROSS and HAVE_QEMU), reason="needs a RISC-V GCC and qemu-system-riscv32")


# ------------------------------------------------------------------ XMODEM against a fake boot ROM

class FakeRom(threading.Thread):
    """Minimal XMODEM-CRC receiver that behaves like the VEGA boot ROM as vegadude drives it:
    it prints a banner, polls with 'C', accepts the first block numbered 0, and waits for a start byte.
    It corrupts the CRC check of one block once, so the sender's retry path is exercised."""

    def __init__(self, corrupt_block=2, first=0, banner=b"\r\nCDAC Boot ROM (fake)\r\nTransfer mode: UART XMODEM\r\n"):
        super().__init__(daemon=True)
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(1)
        self.port = self.srv.getsockname()[1]
        self.corrupt_block = corrupt_block
        self.first = first              # block number the ROM expects first; other numbers are ignored silently
        self.banner = banner
        self.data = bytearray()
        self.naks = 0
        self.start_byte = None
        self.error = None

    def run(self):
        try:
            c, _ = self.srv.accept()
            c.settimeout(5)
            c.sendall(self.banner)
            time.sleep(0.5)
            expect = 0
            got_first = False
            while True:
                if not got_first:
                    c.sendall(b"C")
                    c.settimeout(0.3)
                try:
                    h = c.recv(1)
                except socket.timeout:
                    continue
                c.settimeout(5)
                if not h:
                    return
                if h[0] == vb.EOT:
                    c.sendall(bytes([vb.ACK]))
                    self.start_byte = c.recv(1)[0]
                    return
                assert h[0] == vb.SOH, h
                got_first = True
                rest = b""
                while len(rest) < 132:
                    rest += c.recv(132 - len(rest))
                num, inv, payload, crc = rest[0], rest[1], rest[2:130], rest[130:]
                if num + inv == 255 and expect and num == ((self.first + expect - 1) & 0xFF):
                    c.sendall(bytes([vb.ACK]))       # duplicate of the last block: ACK, do not store
                    continue
                if expect == 0 and num != self.first:
                    got_first = False            # this ROM ignores a wrongly numbered first block
                    continue
                ok = (num + inv == 255 and num == ((self.first + expect) & 0xFF)
                      and int.from_bytes(crc, "big") == vb.crc16_ccitt(payload))
                if ok and expect == self.corrupt_block and self.naks == 0:
                    ok = False                       # simulate line noise once
                if ok:
                    self.data += payload
                    expect += 1
                    c.sendall(bytes([vb.ACK]))
                else:
                    self.naks += 1
                    c.sendall(bytes([vb.NAK]))
        except Exception as e:  # noqa: BLE001
            self.error = e


def test_xmodem_upload_matches_and_retries():
    rom = FakeRom(first=1)          # like the ARIES ECO boot ROM: standard numbering from 1
    rom.start()
    image = bytes((i * 7 + 3) & 0xFF for i in range(1000))      # not a multiple of 128
    ser = serial.serial_for_url(f"socket://127.0.0.1:{rom.port}", timeout=0.5)
    vb.xmodem_send(ser, image, log=lambda s: None, wait_s=10)
    rom.join(5)
    ser.close()
    assert rom.error is None
    assert bytes(rom.data[:len(image)]) == image
    assert set(rom.data[len(image):]) == {vb.SUB}               # padding
    assert len(rom.data) % 128 == 0
    assert rom.naks == 1                                        # the corrupted block was re-sent
    assert rom.start_byte == 0x0D                               # ENTER, as the ARIES ECO ROM asks


def test_xmodem_ignores_c_in_banner_and_falls_back_to_block_0():
    """A ROM that prints 'CDAC...' first and wants vegadude's numbering (first block 0)."""
    rom = FakeRom(corrupt_block=-1, first=0,
                  banner=b"CDAC VEGA Boot\r\nCopyright CDAC\r\nPlease send file using XMODEM and then press ENTER key.\r\n ")
    rom.start()
    image = bytes(range(256)) * 3
    ser = serial.serial_for_url(f"socket://127.0.0.1:{rom.port}", timeout=0.5)
    msgs = []
    vb.xmodem_send(ser, image, log=msgs.append, wait_s=20)
    rom.join(5)
    ser.close()
    assert rom.error is None
    assert bytes(rom.data[:len(image)]) == image
    assert any("board: CDAC VEGA Boot" in m for m in msgs)        # banner shown, its 'C' not taken as a request
    assert any("numbered from 0" in m for m in msgs)


def test_crc16_ccitt_reference_value():
    assert vb.crc16_ccitt(b"123456789") == 0x31C3               # XMODEM CRC check value


def test_aries_memory_map():
    b = vb.BOARDS["aries"]
    assert (b.mon_base, b.app_base, b.app_top) == (0x200000, 0x202000, 0x23E800)
    assert (b.uart_base, b.uart_stride) == (0x10000100, 4)
    sim = vb.BOARDS["qemu-sim"]
    assert sim.app_top - sim.mon_base == b.app_top - b.mon_base   # same 250 KB budget


# ------------------------------------------------------------------ vegamon in QEMU

@pytest.fixture(scope="module")
def mon(tmp_path_factory):
    if not (CROSS and HAVE_QEMU):
        pytest.skip("needs a RISC-V GCC and qemu-system-riscv32")
    m = vb.connect("qemu-sim", CROSS, tmp_path_factory.mktemp("board"), log=lambda s: None)
    yield m
    m.close()


def _app(tmp: Path, body: str, board) -> Path:
    """Build a tiny program for the loader from assembly."""
    (tmp / "app.ld").write_text(vb.app_linker_script(board))
    src = tmp / "app.S"
    src.write_text("    .section .text.init\n    .globl _start\n_start:\n" + body)
    elf = tmp / "app.elf"
    vb.gcc(CROSS, ["-nostdlib", "-T", str(tmp / "app.ld"), str(src), "-o", str(elf)])
    return vb.objcopy_bin(CROSS, elf)


@needs_sim
def test_monitor_probes_core(mon):
    caps = mon.caps
    assert caps.custom0_traps and caps.mtval_holds_insn         # QEMU: both
    assert caps.ecall_traps
    assert caps.mtime_ok                                        # CLINT mtime at 1 tick per 100 instructions
    # QEMU does not carry a written mcycle's overflow into mcycleh, so the wrap test (correctly, for
    # the safe side) does not verify the high halves: rvpqc then unwraps 32-bit counts with mtime
    assert caps.counter("cycle")[0] == 0xB00
    assert caps.counter("instret")[0] == 0xB02
    assert 2001 <= caps.loop_insns <= 2020


@needs_sim
def test_program_returns_exit_code(mon, tmp_path):
    binp = _app(tmp_path, "    li a1, 0\n    mv t0, a0\n    li a0, 0x2a\n    jr t0\n", mon.board)
    mon.run(binp)
    assert mon.expect("RET") == "RET 0000002a"
    assert mon.hello()                                          # still alive


@needs_sim
def test_crash_reports_trap_and_recovers(mon, tmp_path):
    binp = _app(tmp_path, "    ebreak\n", mon.board)
    mon.run(binp)
    line = mon.readline(10)
    assert line.startswith("E 00000003 ")                      # breakpoint, at the program's entry
    assert int(line.split()[2], 16) == mon.board.app_base
    assert mon.readline(10) == "RET e0000003"
    assert mon.hello()


@needs_sim
def test_load_rejects_corruption_and_out_of_range(mon):
    mon.send(f"L {mon.board.app_base - 4:08x} 00000010 00000000")
    assert mon.readline(5) == "ERANGE"
    data = b"\x13\x00\x00\x00" * 64
    mon.send(f"L {mon.board.app_base:08x} {len(data):08x} 12345678")   # wrong CRC on purpose
    assert mon.readline(5) == "K"
    mon.ser.write(data)
    assert mon.readline(5).startswith("BAD ")


@needs_sim
@pytest.mark.parametrize("ecall", [False, True])
def test_qrvc_circuit_on_board_flow(mon, ecall):
    import numpy as np
    import qemu_run
    from qrvc.compiler import compile_qasm
    src = (ROOT / "examples" / "ghz_qasm2.qasm").read_text()
    out = compile_qasm(src, "rvq-ref", "ghz.qasm")
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        board = qemu_run.MonitorBoard(mon, qemu_run.build_firmware(out, Path(t), CROSS, mon.board, ecall))
        dev = qemu_run.QuantumDevice(out)
        rng = np.random.default_rng(1)
        seen = set()
        for _ in range(20):
            dev.new_shot(rng)
            bits, traps = qemu_run.run_shot(board, dev)
            seen.add(qemu_run.key(bits))
        board.close()
    assert seen <= {"0" * len(bits), "1" * len(bits)} and len(seen) == 2   # GHZ: all zeros or all ones
    assert mon.hello()
