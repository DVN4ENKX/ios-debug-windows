"""Tiny AArch64 encoder used by tests to build Mach-O fixtures."""

from __future__ import annotations

MASK64 = (1 << 64) - 1


def _chk(value: int, low: int, high: int, what: str) -> int:
    if not low <= value <= high:
        raise ValueError(f"{what}={value} outside [{low}, {high}]")
    return value


def movz(rd: int, imm: int, shift: int = 0, sf: bool = True) -> int:
    base = 0xD2800000 if sf else 0x52800000
    _chk(imm, 0, 0xFFFF, "imm16")
    _chk(shift, 0, 48, "shift")
    if shift % 16:
        raise ValueError("movz shift must be a multiple of 16")
    return base | ((shift // 16) << 21) | (imm << 5) | rd


def movn(rd: int, imm: int, shift: int = 0, sf: bool = True) -> int:
    base = 0x92800000 if sf else 0x12800000
    return base | ((shift // 16) << 21) | (imm << 5) | rd


def movk(rd: int, imm: int, shift: int = 0, sf: bool = True) -> int:
    base = 0xF2800000 if sf else 0x72800000
    return base | ((shift // 16) << 21) | (imm << 5) | rd


def _addsub_imm(rd: int, rn: int, imm: int, sf: bool, sub: bool, setflags: bool, shift12: bool) -> int:
    if sf:
        base = {(False, False): 0x91000000, (True, False): 0xD1000000,
                (False, True): 0xB1000000, (True, True): 0xF1000000}[(sub, setflags)]
    else:
        base = {(False, False): 0x11000000, (True, False): 0x51000000,
                (False, True): 0x31000000, (True, True): 0x71000000}[(sub, setflags)]
    _chk(imm, 0, 0xFFF, "imm12")
    return base | (0x400000 if shift12 else 0) | (imm << 10) | (rn << 5) | rd


def add_imm(rd: int, rn: int, imm: int, sf: bool = True, setflags: bool = False, shift12: bool = False) -> int:
    return _addsub_imm(rd, rn, imm, sf, False, setflags, shift12)


def sub_imm(rd: int, rn: int, imm: int, sf: bool = True, setflags: bool = False, shift12: bool = False) -> int:
    return _addsub_imm(rd, rn, imm, sf, True, setflags, shift12)


def cmp_imm(rn: int, imm: int, sf: bool = True) -> int:
    return sub_imm(31, rn, imm, sf, setflags=True)


def _reg_op(base64: int, base32: int, rd: int, rn: int, rm: int, sf: bool, kind: int = 0, amount: int = 0) -> int:
    base = base64 if sf else base32
    return base | (kind << 22) | (rm << 16) | (amount << 10) | (rn << 5) | rd


def add_reg(rd: int, rn: int, rm: int, sf: bool = True, setflags: bool = False) -> int:
    base64 = 0xAB000000 if setflags else 0x8B000000
    base32 = 0x2B000000 if setflags else 0x0B000000
    return _reg_op(base64, base32, rd, rn, rm, sf)


def sub_reg(rd: int, rn: int, rm: int, sf: bool = True, setflags: bool = False) -> int:
    base64 = 0xEB000000 if setflags else 0xCB000000
    base32 = 0x6B000000 if setflags else 0x4B000000
    return _reg_op(base64, base32, rd, rn, rm, sf)


def cmp_reg(rn: int, rm: int, sf: bool = True) -> int:
    return sub_reg(31, rn, rm, sf, setflags=True)


def mov_reg(rd: int, rm: int, sf: bool = True) -> int:
    return _reg_op(0xAA000000, 0x2A000000, rd, 31, rm, sf)


def lsl_imm(rd: int, rn: int, amount: int, sf: bool = True) -> int:
    bits = 64 if sf else 32
    if not 1 <= amount < bits:
        raise ValueError("lsl amount out of range")
    return _bitfield(2, rd, rn, bits - amount, bits - 1 - amount, sf)


def lsr_imm(rd: int, rn: int, amount: int, sf: bool = True) -> int:
    bits = 64 if sf else 32
    return _bitfield(2, rd, rn, amount, bits - 1, sf)


def asr_imm(rd: int, rn: int, amount: int, sf: bool = True) -> int:
    bits = 64 if sf else 32
    return _bitfield(0, rd, rn, amount, bits - 1, sf)


def _bitfield(opc: int, rd: int, rn: int, immr: int, imms: int, sf: bool) -> int:
    if sf:
        base = (0x93000000, 0xB3000000, 0xD3000000)[opc]
    else:
        base = (0x13000000, 0x33000000, 0x53000000)[opc]
    n = 1 if sf else 0
    _chk(immr, 0, 63, "immr")
    _chk(imms, 0, 63, "imms")
    return base | (n << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd


def uxtb(rd: int, rn: int, sf: bool = False) -> int:
    return _bitfield(2, rd, rn, 0, 7, sf)


def uxth(rd: int, rn: int, sf: bool = False) -> int:
    return _bitfield(2, rd, rn, 0, 15, sf)


def uxtw(rd: int, rn: int) -> int:
    return _bitfield(2, rd, rn, 0, 31, True)


def sxtb(rd: int, rn: int, sf: bool = False) -> int:
    return _bitfield(0, rd, rn, 0, 7, sf)


def sxth(rd: int, rn: int, sf: bool = False) -> int:
    return _bitfield(0, rd, rn, 0, 15, sf)


def sxtw(rd: int, rn: int) -> int:
    return _bitfield(0, rd, rn, 0, 31, True)


def madd(rd: int, rn: int, rm: int, ra: int, sf: bool = True, sub: bool = False) -> int:
    base = 0x9B000000 if sf else 0x1B000000
    return base | (rm << 16) | (ra << 10) | (rn << 5) | rd | (0x8000 if sub else 0)


def mul(rd: int, rn: int, rm: int, sf: bool = True) -> int:
    return madd(rd, rn, rm, 31, sf)


def udiv(rd: int, rn: int, rm: int, sf: bool = True) -> int:
    base = 0x9AC00800 if sf else 0x1AC00800
    return base | (rm << 16) | (rn << 5) | rd


def sdiv(rd: int, rn: int, rm: int, sf: bool = True) -> int:
    base = 0x9AC00C00 if sf else 0x1AC00C00
    return base | (rm << 16) | (rn << 5) | rd


def csel(rd: int, rn: int, rm: int, cond: int, sf: bool = True) -> int:
    base = 0x9A800000 if sf else 0x1A800000
    return base | (rm << 16) | (cond << 12) | (rn << 5) | rd


def cset(rd: int, cond: int, sf: bool = True) -> int:
    return csel(rd, 31, 31, cond ^ 1, sf) | 0x400


def ccmp_imm(rn: int, imm: int, nzcv: int, cond: int, sf: bool = True) -> int:
    base = 0xFA400000 if sf else 0x7A400000
    return base | ((imm & 0x1F) << 16) | (cond << 12) | 0x800 | (rn << 5) | (nzcv & 0xF)


def _ldst_imm(base: int, rt: int, rn: int, offset: int, size: int) -> int:
    if offset % size:
        raise ValueError("load/store offset is not a multiple of the access size")
    imm12 = offset // size
    _chk(imm12, 0, 0xFFF, "imm12")
    return base | (imm12 << 10) | (rn << 5) | rt


def ldr(rt: int, rn: int, offset: int = 0, size: int = 8) -> int:
    base = {1: 0x39400000, 2: 0x79400000, 4: 0xB9400000, 8: 0xF9400000}[size]
    return _ldst_imm(base, rt, rn, offset, size)


def str(rt: int, rn: int, offset: int = 0, size: int = 8) -> int:
    base = {1: 0x39000000, 2: 0x79000000, 4: 0xB9000000, 8: 0xF9000000}[size]
    return _ldst_imm(base, rt, rn, offset, size)


def ldrsw(rt: int, rn: int, offset: int = 0) -> int:
    return _ldst_imm(0xB9800000, rt, rn, offset, 4)


def ldrb(rt: int, rn: int, offset: int = 0) -> int:
    return ldr(rt, rn, offset, 1)


def strb(rt: int, rn: int, offset: int = 0) -> int:
    return str(rt, rn, offset, 1)


def ldrh(rt: int, rn: int, offset: int = 0) -> int:
    return ldr(rt, rn, offset, 2)


def strh(rt: int, rn: int, offset: int = 0) -> int:
    return str(rt, rn, offset, 2)


def _ldst_offset(base_store: int, base_load: int, rt: int, rn: int, offset: int, size: int, op2: int) -> int:
    _chk(offset, -256, 255, "imm9")
    base = base_load if rt is None else base_store
    return base | ((offset & 0x1FF) << 12) | (op2 << 10) | (rn << 5) | (rt or 0)


def str_pre(rt: int, rn: int, offset: int, size: int = 8) -> int:
    base = {1: 0x38000000, 2: 0x78000000, 4: 0xB8000000, 8: 0xF8000000}[size]
    return _ldst_offset(base, base, rt, rn, offset, size, 3)


def ldr_pre(rt: int, rn: int, offset: int, size: int = 8) -> int:
    base = {1: 0x38400000, 2: 0x78400000, 4: 0xB8400000, 8: 0xF8400000}[size]
    return _ldst_offset(base, base, rt, rn, offset, size, 3)


def str_post(rt: int, rn: int, offset: int, size: int = 8) -> int:
    base = {1: 0x38000000, 2: 0x78000000, 4: 0xB8000000, 8: 0xF8000000}[size]
    return _ldst_offset(base, base, rt, rn, offset, size, 1)


def ldr_post(rt: int, rn: int, offset: int, size: int = 8) -> int:
    base = {1: 0x38400000, 2: 0x78400000, 4: 0xB8400000, 8: 0xF8400000}[size]
    return _ldst_offset(base, base, rt, rn, offset, size, 1)


def stur(rt: int, rn: int, offset: int, size: int = 8) -> int:
    base = {1: 0x38000000, 2: 0x78000000, 4: 0xB8000000, 8: 0xF8000000}[size]
    return _ldst_offset(base, base, rt, rn, offset, size, 0)


def ldur(rt: int, rn: int, offset: int, size: int = 8) -> int:
    base = {1: 0x38400000, 2: 0x78400000, 4: 0xB8400000, 8: 0xF8400000}[size]
    return _ldst_offset(base, base, rt, rn, offset, size, 0)


def _pair(base: int, rt: int, rt2: int, rn: int, offset: int, size: int) -> int:
    if offset % size:
        raise ValueError("pair offset is not a multiple of the element size")
    imm7 = offset // size
    _chk(imm7, -64, 63, "imm7")
    return base | ((imm7 & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt


def stp(rt: int, rt2: int, rn: int, offset: int = 0, size: int = 8, mode: str = "off") -> int:
    table = {
        (8, "off"): 0xA9000000, (8, "pre"): 0xA9800000, (8, "post"): 0xA8800000,
        (4, "off"): 0x29000000, (4, "pre"): 0x29800000, (4, "post"): 0x28800000,
    }
    return _pair(table[(size, mode)], rt, rt2, rn, offset, size)


def ldp(rt: int, rt2: int, rn: int, offset: int = 0, size: int = 8, mode: str = "off") -> int:
    table = {
        (8, "off"): 0xA9400000, (8, "pre"): 0xA9C00000, (8, "post"): 0xA8C00000,
        (4, "off"): 0x29400000, (4, "pre"): 0x29C00000, (4, "post"): 0x28C00000,
    }
    return _pair(table[(size, mode)], rt, rt2, rn, offset, size)


def ldpsw(rt: int, rt2: int, rn: int, offset: int = 0, mode: str = "off") -> int:
    table = {"off": 0x69400000, "pre": 0x69C00000, "post": 0x68C00000}
    return _pair(table[mode], rt, rt2, rn, offset, 4)


def b(offset: int) -> int:
    return 0x14000000 | ((offset // 4) & 0x03FFFFFF)


def bl(offset: int) -> int:
    return 0x94000000 | ((offset // 4) & 0x03FFFFFF)


def bcond(cond: int, offset: int) -> int:
    return 0x54000000 | (((offset // 4) & 0x7FFFF) << 5) | cond


def cbz(rt: int, offset: int, sf: bool = True) -> int:
    base = 0xB4000000 if sf else 0x34000000
    return base | (((offset // 4) & 0x7FFFF) << 5) | rt


def cbnz(rt: int, offset: int, sf: bool = True) -> int:
    return cbz(rt, offset, sf) | 0x01000000


def tbz(rt: int, bit: int, offset: int) -> int:
    return 0x36000000 | (((bit >> 5) & 1) << 31) | ((bit & 0x1F) << 19) | (((offset // 4) & 0x3FFF) << 5) | rt


def tbnz(rt: int, bit: int, offset: int) -> int:
    return tbz(rt, bit, offset) | 0x01000000


def br(rn: int) -> int:
    return 0xD61F0000 | (rn << 5)


def blr(rn: int) -> int:
    return 0xD63F0000 | (rn << 5)


def ret(rn: int = 30) -> int:
    return 0xD65F0000 | (rn << 5)


def nop() -> int:
    return 0xD503201F


def svc(number: int = 0x80) -> int:
    return 0xD4000001 | ((number & 0xFFFF) << 5)


def brk(number: int = 0) -> int:
    return 0xD4200000 | ((number & 0xFFFF) << 5)


def adr(rd: int, offset: int) -> int:
    imm = offset & 0x1FFFFF
    immlo = imm & 3
    immhi = (imm >> 2) & 0x7FFFF
    return 0x10000000 | (immlo << 29) | (immhi << 5) | rd


def adrp(rd: int, target: int, pc: int) -> int:
    delta = (target >> 12) - (pc >> 12)
    _chk(delta, -(1 << 20), (1 << 20) - 1, "adrp pages")
    imm = delta & 0x1FFFFF
    immlo = imm & 3
    immhi = (imm >> 2) & 0x7FFFF
    return 0x90000000 | (immlo << 29) | (immhi << 5) | rd


def ldr_literal(rt: int, offset: int, size: int = 8) -> int:
    base = 0x58000000 if size == 8 else 0x18000000
    return base | (((offset // 4) & 0x7FFFF) << 5) | rt


def rev(rd: int, rn: int, sf: bool = True) -> int:
    base = 0xDAC00C00 if sf else 0x5AC00800
    return base | (rn << 5) | rd
