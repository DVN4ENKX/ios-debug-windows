"""AArch64 user-mode interpreter: decoder, semantics, condition flags.

The interpreter implements the integer subset emitted by clang/swift for
ordinary application logic: moves, arithmetic, bitfields, branches, loads,
stores, conditional selects and syscall/branch traps. Floating point, SIMD,
atomics and pointer authentication are rejected explicitly instead of being
silently mis-executed.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .memory import Memory, MemoryError_

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1


class CpuError(Exception):
    """Base class for emulation failures."""


class Undecoded(CpuError):
    def __init__(self, word: int, pc: int):
        self.word = word
        self.pc = pc
        super().__init__(f"unsupported instruction 0x{word:08x} at pc=0x{pc:x}")


class EmulationError(CpuError):
    def __init__(self, pc: int, message: str):
        self.pc = pc
        super().__init__(f"{message} at pc=0x{pc:x}")


class BreakpointTrap(CpuError):
    def __init__(self, pc: int, imm: int):
        self.pc = pc
        self.imm = imm
        super().__init__(f"brk #{imm} at pc=0x{pc:x}")


class SystemCall(CpuError):
    def __init__(self, pc: int, number: int):
        self.pc = pc
        self.number = number
        super().__init__(f"svc #{number} at pc=0x{pc:x}")


class ExceptionReturn(CpuError):
    """Raised by the runtime to unwind out of the interpreter."""

    def __init__(self, code: int):
        self.code = code
        super().__init__(f"program exited with code {code}")


@dataclass(frozen=True)
class Insn:
    mnemonic: str
    text: str
    handler: object


COND_NAMES = (
    "eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc",
    "hi", "ls", "ge", "lt", "gt", "le", "al", "nv",
)


def sx(value: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (value ^ sign) - sign


def ror(value: int, amount: int, bits: int) -> int:
    mask = (1 << bits) - 1
    value &= mask
    amount %= bits
    if amount == 0:
        return value
    return ((value >> amount) | (value << (bits - amount))) & mask


def add_with_carry(x: int, y: int, carry: int, bits: int):
    mask = (1 << bits) - 1
    x &= mask
    y &= mask
    usum = x + y + carry
    result = usum & mask
    ssum = sx(x, bits) + sx(y, bits) + carry
    n = 1 if result >> (bits - 1) else 0
    z = 1 if result == 0 else 0
    c = 1 if usum > mask else 0
    v = 1 if sx(result, bits) != ssum else 0
    return result, (n, z, c, v)


def replicate(element: int, esize: int, datasize: int) -> int:
    out = 0
    for shift in range(0, datasize, esize):
        out |= (element & ((1 << esize) - 1)) << shift
    return out


def decode_bit_masks(n: int, imms: int, immr: int, immediate: bool, datasize: int):
    combined = (n << 6) | ((~imms) & 0x3F)
    length = combined.bit_length() - 1 if combined else -1
    if length < 1:
        raise Undecoded(0, 0)
    levels = (1 << length) - 1
    s = imms & levels
    r = immr & levels
    if immediate and s == levels:
        raise Undecoded(0, 0)
    esize = 1 << length
    if esize > datasize:
        raise Undecoded(0, 0)
    welem = (1 << (s + 1)) - 1
    welem = ror(welem, r, esize)
    wmask = replicate(welem, esize, datasize)
    telem = (1 << (s + 1)) - 1
    if s + 1 >= esize:
        telem = (1 << esize) - 1
    tmask = replicate(telem, esize, datasize)
    return wmask, tmask


def cond_holds(cpu: "CPU", cond: int) -> bool:
    if cond == 0xE:
        return True
    if cond == 0xF:
        return False
    n, z, c, v = cpu.n, cpu.z, cpu.c, cpu.v
    if cond < 0x8:
        return (z == 1, z == 0, c == 1, c == 0, n == 1, n == 0, v == 1, v == 0)[cond]
    if cond == 0x8:
        return c == 1 and z == 0
    if cond == 0x9:
        return not (c == 1 and z == 0)
    if cond == 0xA:
        return n == v
    if cond == 0xB:
        return n != v
    if cond == 0xC:
        return z == 0 and n == v
    return not (z == 0 and n == v)


def reg_name(num: int, sf: bool, sp: bool = False) -> str:
    if num == 31:
        return "sp" if sp else ("xzr" if sf else "wzr")
    return ("x" if sf else "w") + str(num)


def _shift_name(kind: int) -> str:
    return ("lsl", "lsr", "asr", "ror")[kind]


class CPU:
    def __init__(self, mem: Memory):
        self.mem = mem
        self.x = [0] * 31
        self.sp = 0
        self.pc = 0
        self.n = self.z = self.c = self.v = 0
        self.icount = 0
        self.shims: dict[str, object] = {}
        self.trampolines: dict[int, str] = {}
        self.trace = None
        self.last_error: CpuError | None = None

    def reset(self) -> None:
        self.x = [0] * 31
        self.sp = 0
        self.pc = 0
        self.n = self.z = self.c = self.v = 0
        self.icount = 0

    def reg(self, num: int, sp: bool = False) -> int:
        if num == 31:
            return self.sp if sp else 0
        return self.x[num]

    def set_reg(self, num: int, value: int, sf: bool = True, sp: bool = False) -> None:
        value &= MASK64 if sf else MASK32
        if num == 31:
            if sp:
                self.sp = value & MASK64
            return
        self.x[num] = value

    def set_nzcv(self, flags: tuple[int, int, int, int]) -> None:
        self.n, self.z, self.c, self.v = flags

    def nzcv(self) -> int:
        return (self.n << 3) | (self.z << 2) | (self.c << 1) | self.v

    def set_nzcv_bits(self, bits: int) -> None:
        self.n = (bits >> 3) & 1
        self.z = (bits >> 2) & 1
        self.c = (bits >> 1) & 1
        self.v = bits & 1

    def step(self) -> None:
        if self.pc in self.trampolines:
            self._dispatch_import()
            return
        pc = self.pc
        try:
            word = self.mem.read_u32(pc)
        except MemoryError_ as exc:
            raise EmulationError(pc, f"cannot fetch instruction: {exc}") from exc
        if pc & 3:
            raise EmulationError(pc, "instruction fetch from a misaligned address")
        insn = decode(word, pc)
        self.pc = (pc + 4) & MASK64
        self.icount += 1
        if self.trace is not None:
            self.trace(self, pc, insn)
        insn.handler(self, word, pc)

    def _dispatch_import(self) -> None:
        name = self.trampolines[self.pc]
        shim = self.shims.get(name)
        if shim is None:
            raise EmulationError(
                self.pc,
                f"import '{name}' is not implemented by the Darwin runtime",
            )
        self.pc = self.reg(30)
        result = shim(self)
        if result is not None:
            self.set_reg(0, result)
        if self.pc == 0:
            raise EmulationError(self.pc, f"import '{name}' returned to address 0")

    def run(self, limit: int = 10_000_000) -> None:
        for _ in range(limit):
            self.step()
        raise EmulationError(self.pc, f"instruction limit {limit} exhausted")


def _mem_read(cpu: CPU, addr: int, size: int, pc: int) -> int:
    try:
        return int.from_bytes(cpu.mem.read(addr, size), "little")
    except MemoryError_ as exc:
        raise EmulationError(pc, f"load from 0x{addr:x} failed: {exc}") from exc


def _mem_write(cpu: CPU, addr: int, value: int, size: int, pc: int) -> None:
    try:
        cpu.mem.write(addr, int(value & ((1 << (size * 8)) - 1)).to_bytes(size, "little"))
    except MemoryError_ as exc:
        raise EmulationError(pc, f"store to 0x{addr:x} failed: {exc}") from exc


def _h_nop(cpu: CPU, w: int, pc: int) -> None:
    return


def _h_brk(cpu: CPU, w: int, pc: int) -> None:
    raise BreakpointTrap(pc, (w >> 5) & 0xFFFF)


def _h_svc(cpu: CPU, w: int, pc: int) -> None:
    raise SystemCall(pc, (w >> 5) & 0xFFFF)


def _h_udf(cpu: CPU, w: int, pc: int) -> None:
    raise EmulationError(pc, f"udf #{w & 0xFFFF}")


def _h_trap(cpu: CPU, w: int, pc: int) -> None:
    raise Undecoded(w, pc)


def _h_mrs_nzcv(cpu: CPU, w: int, pc: int) -> None:
    cpu.set_reg(w & 31, cpu.nzcv())


def _h_msr_nzcv(cpu: CPU, w: int, pc: int) -> None:
    cpu.set_nzcv_bits(cpu.reg(w & 31) & 0xF)


def _branch_target(pc: int, imm: int) -> int:
    return (pc + imm) & MASK64


def _h_b(cpu: CPU, w: int, pc: int) -> None:
    cpu.pc = _branch_target(pc, sx(w & 0x03FFFFFF, 26) << 2)


def _h_bl(cpu: CPU, w: int, pc: int) -> None:
    cpu.set_reg(30, pc + 4)
    cpu.pc = _branch_target(pc, sx(w & 0x03FFFFFF, 26) << 2)


def _h_bcond(cpu: CPU, w: int, pc: int) -> None:
    cond = w & 0xF
    if cond_holds(cpu, cond):
        cpu.pc = _branch_target(pc, sx((w >> 5) & 0x7FFFF, 19) << 2)


def _h_cbz(cpu: CPU, w: int, pc: int) -> None:
    sf = bool(w >> 31)
    value = cpu.reg(w & 31) & (MASK64 if sf else MASK32)
    nonzero = bool((w >> 24) & 1)
    if bool(value) == nonzero:
        cpu.pc = _branch_target(pc, sx((w >> 5) & 0x7FFFF, 19) << 2)


def _h_tbz(cpu: CPU, w: int, pc: int) -> None:
    bit = ((w >> 26) & 0x20) | ((w >> 19) & 0x1F)
    value = cpu.reg(w & 31)
    nonzero = bool((w >> 24) & 1)
    if bool((value >> bit) & 1) == nonzero:
        cpu.pc = _branch_target(pc, sx((w >> 5) & 0x3FFF, 14) << 2)


def _h_br(cpu: CPU, w: int, pc: int) -> None:
    cpu.pc = cpu.reg((w >> 5) & 31)


def _h_blr(cpu: CPU, w: int, pc: int) -> None:
    target = cpu.reg((w >> 5) & 31)
    cpu.set_reg(30, pc + 4)
    cpu.pc = target


def _h_ret(cpu: CPU, w: int, pc: int) -> None:
    cpu.pc = cpu.reg((w >> 5) & 31)


def _h_adr(cpu: CPU, w: int, pc: int) -> None:
    sf = bool(w >> 31)
    immlo = (w >> 29) & 3
    immhi = (w >> 5) & 0x7FFFF
    imm = sx((immhi << 2) | immlo, 21)
    if sf:
        base = pc & ~0xFFF
        value = (base + (imm << 12)) & MASK64
    else:
        value = pc + imm
    cpu.set_reg(w & 31, value, sf=sf)


def _h_addsub_imm(cpu: CPU, w: int, pc: int) -> None:
    sf = bool(w >> 31)
    bits = 64 if sf else 32
    op = (w >> 30) & 1
    setflags = (w >> 29) & 1
    shift = 12 if (w >> 22) & 1 else 0
    imm = ((w >> 10) & 0xFFF) << shift
    rn = (w >> 5) & 31
    rd = w & 31
    a = cpu.reg(rn, sp=True)
    if op == 0:
        result, flags = add_with_carry(a, imm, 0, bits)
    else:
        result, flags = add_with_carry(a, (~imm) & ((1 << bits) - 1), 1, bits)
    if setflags:
        cpu.set_nzcv(flags)
    cpu.set_reg(rd, result, sf=sf, sp=not setflags)


def _h_addsub_shift(cpu: CPU, w: int, pc: int) -> None:
    sf = bool(w >> 31)
    bits = 64 if sf else 32
    mask = MASK64 if sf else MASK32
    op = (w >> 30) & 1
    setflags = (w >> 29) & 1
    shift_kind = (w >> 22) & 3
    rm = (w >> 16) & 31
    amount = (w >> 10) & 0x3F
    rn = (w >> 5) & 31
    rd = w & 31
    operand = cpu.reg(rm) & mask
    if amount:
        if shift_kind == 0:
            operand = (operand << amount) & mask
        elif shift_kind == 1:
            operand = (operand >> amount) & mask
        elif shift_kind == 2:
            operand = (sx(operand, bits) >> amount) & mask
        else:
            operand = ror(operand, amount, bits)
    a = cpu.reg(rn, sp=True)
    if op == 0:
        result, flags = add_with_carry(a, operand, 0, bits)
    else:
        result, flags = add_with_carry(a, (~operand) & mask, 1, bits)
    if setflags:
        cpu.set_nzcv(flags)
    cpu.set_reg(rd, result, sf=sf, sp=True)


def _h_addsub_ext(cpu: CPU, w: int, pc: int) -> None:
    sf = bool(w >> 31)
    bits = 64 if sf else 32
    mask = MASK64 if sf else MASK32
    op = (w >> 30) & 1
    setflags = (w >> 29) & 1
    option = (w >> 13) & 7
    amount = (w >> 10) & 7
    rm = (w >> 16) & 31
    rn = (w >> 5) & 31
    rd = w & 31
    raw = cpu.reg(rm)
    if option == 0:
        operand = raw & 0xFF
    elif option == 1:
        operand = raw & 0xFFFF
    elif option == 2:
        operand = raw & MASK32
    elif option == 3:
        operand = raw & MASK64
    elif option == 4:
        operand = sx(raw & 0xFF, 8) & MASK64
    elif option == 5:
        operand = sx(raw & 0xFFFF, 16) & MASK64
    elif option == 6:
        operand = sx(raw & MASK32, 32) & MASK64
    else:
        operand = raw
    operand = (operand << amount) & mask
    a = cpu.reg(rn, sp=True)
    if op == 0:
        result, flags = add_with_carry(a, operand, 0, bits)
    else:
        result, flags = add_with_carry(a, (~operand) & mask, 1, bits)
    if setflags:
        cpu.set_nzcv(flags)
    cpu.set_reg(rd, result, sf=sf, sp=not setflags)


def _h_logical_imm(cpu: CPU, w: int, pc: int) -> None:
    sf = bool(w >> 31)
    bits = 64 if sf else 32
    opc = (w >> 29) & 3
    n = (w >> 22) & 1
    immr = (w >> 16) & 0x3F
    imms = (w >> 10) & 0x3F
    rn = (w >> 5) & 31
    rd = w & 31
    wmask, _ = decode_bit_masks(n, imms, immr, True, bits)
    a = cpu.reg(rn)
    if opc == 0:
        result = a & wmask
    elif opc == 1:
        result = a | wmask
    elif opc == 2:
        result = a ^ wmask
    else:
        result = a & wmask
        result &= MASK64 if sf else MASK32
        cpu.set_nzcv((1 if result >> (bits - 1) else 0, 1 if result == 0 else 0, 0, 0))
    cpu.set_reg(rd, result, sf=sf)


def _h_logical_shift(cpu: CPU, w: int, pc: int) -> None:
    sf = bool(w >> 31)
    bits = 64 if sf else 32
    mask = MASK64 if sf else MASK32
    opc = (w >> 29) & 3
    shift_kind = (w >> 22) & 3
    rm = (w >> 16) & 31
    amount = (w >> 10) & 0x3F
    rn = (w >> 5) & 31
    rd = w & 31
    operand = cpu.reg(rm) & mask
    if amount:
        if shift_kind == 0:
            operand = (operand << amount) & mask
        elif shift_kind == 1:
            operand = operand >> amount
        elif shift_kind == 2:
            operand = (sx(operand, bits) >> amount) & mask
        else:
            operand = ror(operand, amount, bits)
    a = cpu.reg(rn)
    if opc == 0:
        result = a & operand
    elif opc == 1:
        result = a | operand
    elif opc == 2:
        result = a ^ operand
    else:
        result = a & operand
        result &= mask
        cpu.set_nzcv((1 if result >> (bits - 1) else 0, 1 if result == 0 else 0, 0, 0))
    cpu.set_reg(rd, result, sf=sf)


def _h_movewide(cpu: CPU, w: int, pc: int) -> None:
    sf = bool(w >> 31)
    bits = 64 if sf else 32
    mask = MASK64 if sf else MASK32
    opc = (w >> 29) & 3
    hw = ((w >> 21) & 3) * 16
    imm = ((w >> 5) & 0xFFFF) << hw
    rd = w & 31
    if opc == 0:
        value = (~imm) & mask
    elif opc == 2:
        value = imm & mask
    elif opc == 3:
        value = (cpu.reg(rd) & ~(0xFFFF << hw)) | (imm & mask)
        value &= mask
    else:
        raise Undecoded(w, pc)
    cpu.set_reg(rd, value, sf=sf)


def _h_bitfield(cpu: CPU, w: int, pc: int) -> None:
    sf = bool(w >> 31)
    bits = 64 if sf else 32
    mask = MASK64 if sf else MASK32
    opc = (w >> 29) & 3
    immr = (w >> 16) & 0x3F
    imms = (w >> 10) & 0x3F
    rn = (w >> 5) & 31
    rd = w & 31
    src = cpu.reg(rn) & mask
    old = cpu.reg(rd) & mask
    if opc in (0, 2):
        if imms < immr:
            width = imms + 1
            shift = bits - immr
            value = ((src & ((1 << width) - 1)) << shift) & mask
            if opc == 0:
                value = sx(value, min(shift + width, bits)) & mask
        else:
            width = imms - immr + 1
            value = (src >> immr) & ((1 << width) - 1)
            if opc == 0:
                value = sx(value, width) & mask
    elif opc == 1:
        if imms < immr:
            lsb = bits - immr
            width = imms + 1
        else:
            lsb = immr
            width = imms - immr + 1
        insert = (((1 << width) - 1) << lsb) & mask
        value = (old & ~insert) | ((src << lsb) & insert)
    else:
        raise Undecoded(w, pc)
    cpu.set_reg(rd, value & mask, sf=sf)


def _h_madd(cpu: CPU, w: int, pc: int) -> None:
    sf = bool(w >> 31)
    bits = 64 if sf else 32
    mask = MASK64 if sf else MASK32
    rm = (w >> 16) & 31
    ra = (w >> 10) & 31
    rn = (w >> 5) & 31
    rd = w & 31
    product = (cpu.reg(rn) * cpu.reg(rm)) & mask
    if (w >> 15) & 1:
        value = (cpu.reg(ra) - product) & mask
    else:
        value = (cpu.reg(ra) + product) & mask
    cpu.set_reg(rd, value, sf=sf)


def _h_dp2(cpu: CPU, w: int, pc: int) -> None:
    sf = bool(w >> 31)
    bits = 64 if sf else 32
    mask = MASK64 if sf else MASK32
    rm = (w >> 16) & 31
    opcode = (w >> 10) & 0x3F
    rn = (w >> 5) & 31
    rd = w & 31
    a = cpu.reg(rn) & mask
    b = cpu.reg(rm) & mask
    if opcode == 2:
        value = 0 if b == 0 else a // b
        value &= mask
    elif opcode == 3:
        if b == 0:
            value = 0
        else:
            numerator = sx(a, bits)
            denominator = sx(b, bits)
            quotient = abs(numerator) // abs(denominator)
            if (numerator < 0) != (denominator < 0):
                quotient = -quotient
            value = quotient & mask
    elif opcode == 8:
        value = (a << (b & (bits - 1))) & mask
    elif opcode == 9:
        value = a >> (b & (bits - 1))
    elif opcode == 10:
        value = (sx(a, bits) >> (b & (bits - 1))) & mask
    elif opcode == 11:
        value = ror(a, b & (bits - 1), bits)
    else:
        raise Undecoded(w, pc)
    cpu.set_reg(rd, value, sf=sf)


def _h_csel(cpu: CPU, w: int, pc: int) -> None:
    sf = bool(w >> 31)
    mask = MASK64 if sf else MASK32
    op = (w >> 30) & 1
    rm = (w >> 16) & 31
    cond = (w >> 12) & 0xF
    op2 = (w >> 10) & 1
    rn = (w >> 5) & 31
    rd = w & 31
    if cond_holds(cpu, cond):
        value = cpu.reg(rn)
    else:
        value = cpu.reg(rm)
        if op == 0:
            if op2 == 0:
                value = value
            else:
                value += 1
        else:
            value = ~value
            if op2 == 1:
                value += 1
    cpu.set_reg(rd, value & mask, sf=sf)


def _h_ccmp(cpu: CPU, w: int, pc: int) -> None:
    sf = bool(w >> 31)
    bits = 64 if sf else 32
    mask = MASK64 if sf else MASK32
    op = (w >> 30) & 1
    rm = (w >> 16) & 31
    cond = (w >> 12) & 0xF
    rn = (w >> 5) & 31
    if (w >> 11) & 1:
        operand = (w >> 16) & 0x1F
        flags_on_false = w & 0xF
    else:
        operand = cpu.reg(rm) & mask
        flags_on_false = operand & 0xF
    a = cpu.reg(rn) & mask
    if cond_holds(cpu, cond):
        if op == 0:
            _, flags = add_with_carry(a, operand & mask, 0, bits)
        else:
            _, flags = add_with_carry(a, (~operand) & mask, 1, bits)
        cpu.set_nzcv(flags)
    else:
        cpu.set_nzcv(
            (
                (flags_on_false >> 3) & 1,
                (flags_on_false >> 2) & 1,
                (flags_on_false >> 1) & 1,
                flags_on_false & 1,
            )
        )


def _h_ldst_imm(cpu: CPU, w: int, pc: int) -> None:
    size = 1 << (w >> 30)
    opc = (w >> 22) & 3
    offset = ((w >> 10) & 0xFFF) * size
    rn = (w >> 5) & 31
    rt = w & 31
    base = cpu.reg(rn, sp=True)
    addr = (base + offset) & MASK64
    _ldst_execute(cpu, w, pc, size, opc, addr, rt, None)


def _ldst_execute(cpu: CPU, w: int, pc: int, size: int, opc: int, addr: int, rt: int, writeback):
    if opc == 0:
        _mem_write(cpu, addr, cpu.reg(rt), size, pc)
    elif opc == 1:
        value = _mem_read(cpu, addr, size, pc)
        cpu.set_reg(rt, value, sf=(size == 8))
    elif opc == 2:
        if size == 8:
            raise Undecoded(w, pc)
        value = sx(_mem_read(cpu, addr, size, pc), size * 8)
        cpu.set_reg(rt, value & MASK64, sf=True)
    else:
        if size == 8:
            raise Undecoded(w, pc)
        value = sx(_mem_read(cpu, addr, size, pc), size * 8)
        cpu.set_reg(rt, value & MASK32, sf=False)
    if writeback is not None:
        base, delta = writeback
        cpu.set_reg(base, (cpu.reg(base, sp=True) + delta) & MASK64, sp=True)


def _h_ldst_unscaled(cpu: CPU, w: int, pc: int) -> None:
    size = 1 << (w >> 30)
    opc = (w >> 22) & 3
    offset = sx((w >> 12) & 0x1FF, 9)
    op2 = (w >> 10) & 3
    rn = (w >> 5) & 31
    rt = w & 31
    base = cpu.reg(rn, sp=True)
    writeback = None
    if op2 == 1:
        writeback = (rn, offset)
        addr = base
    elif op2 == 3:
        writeback = (rn, offset)
        addr = (base + offset) & MASK64
    else:
        addr = (base + offset) & MASK64
    _ldst_execute(cpu, w, pc, size, opc, addr, rt, writeback)


def _h_ldst_reg(cpu: CPU, w: int, pc: int) -> None:
    size = 1 << (w >> 30)
    opc = (w >> 22) & 3
    rm = (w >> 16) & 31
    option = (w >> 13) & 7
    scaled = (w >> 12) & 1
    rn = (w >> 5) & 31
    rt = w & 31
    raw = cpu.reg(rm)
    if option == 0:
        offset = raw & 0xFF
    elif option == 1:
        offset = raw & 0xFFFF
    elif option == 2:
        offset = raw & MASK32
    elif option == 3:
        offset = raw & MASK64
    elif option == 4:
        offset = sx(raw & 0xFF, 8) & MASK64
    elif option == 5:
        offset = sx(raw & 0xFFFF, 16) & MASK64
    elif option == 6:
        offset = sx(raw & MASK32, 32) & MASK64
    else:
        offset = raw
    if scaled:
        offset = (offset << (size.bit_length() - 1)) & MASK64
    addr = (cpu.reg(rn, sp=True) + offset) & MASK64
    _ldst_execute(cpu, w, pc, size, opc, addr, rt, None)


def _h_ldst_pair(cpu: CPU, w: int, pc: int) -> None:
    opc = (w >> 30) & 3
    load = bool((w >> 22) & 1)
    kind = (w >> 23) & 7
    imm = sx((w >> 15) & 0x7F, 7)
    rt2 = (w >> 10) & 31
    rn = (w >> 5) & 31
    rt = w & 31
    if opc == 0:
        size, signed = 4, False
    elif opc == 2:
        size, signed = 8, False
    elif opc == 1 and load:
        size, signed = 4, True
    else:
        raise Undecoded(w, pc)
    base = cpu.reg(rn, sp=True)
    delta = imm * size
    addr = base
    if kind == 3:
        addr = (base + delta) & MASK64
    elif kind == 2:
        addr = (base + delta) & MASK64
    if load:
        first = _mem_read(cpu, addr, size, pc)
        second = _mem_read(cpu, (addr + size) & MASK64, size, pc)
        if signed:
            first = sx(first, 32) & MASK64
            second = sx(second, 32) & MASK64
        cpu.set_reg(rt, first, sf=(size == 8 or signed))
        cpu.set_reg(rt2, second, sf=(size == 8 or signed))
    else:
        _mem_write(cpu, addr, cpu.reg(rt), size, pc)
        _mem_write(cpu, (addr + size) & MASK64, cpu.reg(rt2), size, pc)
    if kind == 1:
        cpu.set_reg(rn, (base + delta) & MASK64, sp=True)
    elif kind == 3:
        cpu.set_reg(rn, addr, sp=True)


def _h_ldr_literal(cpu: CPU, w: int, pc: int) -> None:
    opc = (w >> 30) & 3
    offset = sx((w >> 5) & 0x7FFFF, 19) << 2
    rt = w & 31
    addr = (pc + offset) & MASK64
    if opc == 0:
        cpu.set_reg(rt, _mem_read(cpu, addr, 4, pc), sf=False)
    elif opc == 1:
        cpu.set_reg(rt, _mem_read(cpu, addr, 8, pc), sf=True)
    elif opc == 2:
        cpu.set_reg(rt, sx(_mem_read(cpu, addr, 4, pc), 32) & MASK64, sf=True)
    else:
        return


def _h_dp1(cpu: CPU, w: int, pc: int) -> None:
    sf = bool(w >> 31)
    bits = 64 if sf else 32
    mask = MASK64 if sf else MASK32
    opcode = (w >> 10) & 0x3F
    rn = (w >> 5) & 31
    rd = w & 31
    value = cpu.reg(rn) & mask
    if opcode == 0:
        result = int(f"{value:0{bits}b}"[::-1], 2)
    elif opcode == 1:
        result = 0
        for i in range(0, bits, 16):
            chunk = (value >> i) & 0xFFFF
            result |= int.from_bytes(chunk.to_bytes(2, "little"), "big") << i
    elif opcode == 2:
        result = 0
        for i in range(0, bits, 32):
            result |= int.from_bytes(((value >> i) & MASK32).to_bytes(4, "little"), "big") << i
    elif opcode == 3:
        if bits == 32:
            result = int.from_bytes(value.to_bytes(4, "little"), "big")
        else:
            result = int.from_bytes(value.to_bytes(8, "little"), "big")
    elif opcode == 4:
        result = bits - value.bit_length() if value else bits
    else:
        raise Undecoded(w, pc)
    cpu.set_reg(rd, result & mask, sf=sf)


@lru_cache(maxsize=65536)
def decode(word: int, pc: int = 0) -> Insn:
    """Decode one AArch64 instruction word into text plus a handler."""
    w = word
    if w == 0xD503201F:
        return Insn("nop", "nop", _h_nop)
    if w == 0:
        return Insn("udf", "udf #0", _h_udf)
    if (w & 0xFFFFF01F) == 0xD503201F:
        hint = (w >> 5) & 0x7F
        return Insn("hint", "nop" if hint == 0 else f"hint #{hint}", _h_nop)
    if (w & 0xFFE0001F) == 0xD4200000:
        return Insn("brk", f"brk #{(w >> 5) & 0xFFFF}", _h_brk)
    if (w & 0xFFE0001F) == 0xD4000001:
        return Insn("svc", f"svc #{(w >> 5) & 0xFFFF}", _h_svc)
    if (w & 0xFFFFFFE0) == 0xD53B4200:
        rt = w & 31
        return Insn("mrs", f"mrs {reg_name(rt, True)}, nzcv", _h_mrs_nzcv)
    if (w & 0xFFFFFFE0) == 0xD51B4200:
        rt = w & 31
        return Insn("msr", f"msr nzcv, {reg_name(rt, True)}", _h_msr_nzcv)
    if (w & 0xFFFFFC1F) == 0xD65F0000:
        rn = (w >> 5) & 31
        text = "ret" if rn == 30 else f"ret {reg_name(rn, True)}"
        return Insn("ret", text, _h_ret)
    if (w & 0xFFFFFC1F) == 0xD61F0000:
        rn = (w >> 5) & 31
        return Insn("br", f"br {reg_name(rn, True)}", _h_br)
    if (w & 0xFFFFFC1F) == 0xD63F0000:
        rn = (w >> 5) & 31
        return Insn("blr", f"blr {reg_name(rn, True)}", _h_blr)
    if (w & 0x7C000000) == 0x14000000:
        link = bool(w >> 31)
        target = sx(w & 0x03FFFFFF, 26) << 2
        if link:
            return Insn("bl", f"bl {target:+#x}", _h_bl)
        return Insn("b", f"b {target:+#x}", _h_b)
    if (w & 0xFF000010) == 0x54000000:
        cond = w & 0xF
        target = sx((w >> 5) & 0x7FFFF, 19) << 2
        return Insn("b.cond", f"b.{COND_NAMES[cond]} {target:+#x}", _h_bcond)
    if (w & 0x7E000000) == 0x34000000:
        sf = bool(w >> 31)
        nonzero = bool((w >> 24) & 1)
        rt = w & 31
        target = sx((w >> 5) & 0x7FFFF, 19) << 2
        mnemonic = "cbnz" if nonzero else "cbz"
        return Insn(mnemonic, f"{mnemonic} {reg_name(rt, sf)}, {target:+#x}", _h_cbz)
    if (w & 0x7E000000) == 0x36000000:
        bit = ((w >> 26) & 0x20) | ((w >> 19) & 0x1F)
        nonzero = bool((w >> 24) & 1)
        rt = w & 31
        target = sx((w >> 5) & 0x3FFF, 14) << 2
        mnemonic = "tbnz" if nonzero else "tbz"
        return Insn(mnemonic, f"{mnemonic} {reg_name(rt, True)}, #{bit}, {target:+#x}", _h_tbz)
    if (w & 0x1F000000) == 0x10000000:
        sf = bool(w >> 31)
        immlo = (w >> 29) & 3
        immhi = (w >> 5) & 0x7FFFF
        imm = sx((immhi << 2) | immlo, 21)
        rd = w & 31
        if sf:
            target = (pc & ~0xFFF) + (imm << 12)
            mnemonic = "adrp"
            text = f"adrp {reg_name(rd, True)}, 0x{target & MASK64:x}"
        else:
            mnemonic = "adr"
            text = f"adr {reg_name(rd, True)}, 0x{(pc + imm) & MASK64:x}"
        return Insn(mnemonic, text, _h_adr)
    if (w & 0x1F000000) == 0x11000000:
        sf = bool(w >> 31)
        op = (w >> 30) & 1
        setflags = bool((w >> 29) & 1)
        shift = 12 if (w >> 22) & 1 else 0
        imm = ((w >> 10) & 0xFFF) << shift
        rn = (w >> 5) & 31
        rd = w & 31
        base = "sub" if op else "add"
        mnemonic = base + ("s" if setflags else "")
        if setflags and rd == 31:
            alias = "cmp" if op == 1 else "cmn"
            text = f"{alias} {reg_name(rn, sf, sp=True)}, #{imm:#x}"
        else:
            text = (
                f"{mnemonic} {reg_name(rd, sf, sp=not setflags)}, "
                f"{reg_name(rn, sf, sp=True)}, #{imm:#x}"
            )
        return Insn(mnemonic, text, _h_addsub_imm)
    if (w & 0x1F200000) == 0x0B000000:
        sf = bool(w >> 31)
        op = (w >> 30) & 1
        setflags = bool((w >> 29) & 1)
        shift = (w >> 22) & 3
        rm = (w >> 16) & 31
        amount = (w >> 10) & 0x3F
        rn = (w >> 5) & 31
        rd = w & 31
        base = "sub" if op else "add"
        mnemonic = base + ("s" if setflags else "")
        operand = reg_name(rm, sf)
        if amount:
            operand += f", {_shift_name(shift)} #{amount}"
        text = f"{mnemonic} {reg_name(rd, sf)}, {reg_name(rn, sf)}, {operand}"
        return Insn(mnemonic, text, _h_addsub_shift)
    if (w & 0x1F200000) == 0x0B200000:
        sf = bool(w >> 31)
        op = (w >> 30) & 1
        setflags = bool((w >> 29) & 1)
        option = (w >> 13) & 7
        amount = (w >> 10) & 7
        rm = (w >> 16) & 31
        rn = (w >> 5) & 31
        rd = w & 31
        base = "sub" if op else "add"
        mnemonic = base + ("s" if setflags else "")
        ext = ("uxtb", "uxth", "uxtw", "uxtx", "sxtb", "sxth", "sxtw", "sxtx")[option]
        operand = f"{reg_name(rm, option == 3)}, {ext}"
        if amount:
            operand += f" #{amount}"
        text = (
            f"{mnemonic} {reg_name(rd, sf, sp=not setflags)}, "
            f"{reg_name(rn, sf, sp=True)}, {operand}"
        )
        return Insn(mnemonic, text, _h_addsub_ext)
    if (w & 0x1F800000) == 0x12000000:
        sf = bool(w >> 31)
        opc = (w >> 29) & 3
        n = (w >> 22) & 1
        immr = (w >> 16) & 0x3F
        imms = (w >> 10) & 0x3F
        rn = (w >> 5) & 31
        rd = w & 31
        try:
            wmask, _ = decode_bit_masks(n, imms, immr, True, 64 if sf else 32)
        except Undecoded:
            return Insn("udf", f"udf ; invalid logical immediate 0x{w:08x}", _h_udf)
        base = ("and", "orr", "eor", "ands")[opc]
        if opc == 3 and rd == 31:
            text = f"tst {reg_name(rn, sf)}, #{wmask:#x}"
        elif opc == 1 and rn == 31:
            text = f"mov {reg_name(rd, sf, sp=True)}, #{wmask:#x}"
        else:
            text = f"{base} {reg_name(rd, sf, sp=opc == 3)}, {reg_name(rn, sf)}, #{wmask:#x}"
        return Insn(base, text, _h_logical_imm)
    if (w & 0x1F000000) == 0x0A000000:
        sf = bool(w >> 31)
        opc = (w >> 29) & 3
        shift = (w >> 22) & 3
        rm = (w >> 16) & 31
        amount = (w >> 10) & 0x3F
        rn = (w >> 5) & 31
        rd = w & 31
        base = ("and", "orr", "eor", "ands")[opc]
        if opc == 3 and rd == 31:
            text = f"tst {reg_name(rn, sf)}, {reg_name(rm, sf)}"
        elif opc == 1 and rn == 31 and amount == 0:
            text = f"mov {reg_name(rd, sf)}, {reg_name(rm, sf)}"
        elif opc == 1 and rn == 31:
            text = f"lsl {reg_name(rd, sf)}, {reg_name(rm, sf)}, #{amount}"
        elif opc == 2 and rn == rm and shift == 1 and amount == 63:
            text = f"mov {reg_name(rd, sf)}, #0"
        else:
            operand = reg_name(rm, sf)
            if amount:
                operand += f", {_shift_name(shift)} #{amount}"
            text = f"{base} {reg_name(rd, sf)}, {reg_name(rn, sf)}, {operand}"
        return Insn(base, text, _h_logical_shift)
    if (w & 0x1F800000) == 0x12800000:
        sf = bool(w >> 31)
        opc = (w >> 29) & 3
        hw = ((w >> 21) & 3) * 16
        imm = (w >> 5) & 0xFFFF
        rd = w & 31
        names = {0: "movn", 2: "movz", 3: "movk"}
        if opc not in names:
            return Insn("udf", f"udf ; invalid move wide 0x{w:08x}", _h_udf)
        mnemonic = names[opc]
        shift = f", lsl #{hw}" if hw else ""
        return Insn(mnemonic, f"{mnemonic} {reg_name(rd, sf)}, #{imm:#x}{shift}", _h_movewide)
    if (w & 0x1F800000) == 0x13000000:
        sf = bool(w >> 31)
        opc = (w >> 29) & 3
        imms = (w >> 10) & 0x3F
        immr = (w >> 16) & 0x3F
        rn = (w >> 5) & 31
        rd = w & 31
        bits = 64 if sf else 32
        base = ("sbfm", "bfm", "ubfm")[opc] if opc != 3 else "udf"
        if base == "udf":
            return Insn("udf", f"udf ; invalid bitfield 0x{w:08x}", _h_udf)
        dst = reg_name(rd, sf)
        src = reg_name(rn, sf)
        text = f"{base} {dst}, {src}, #{immr}, #{imms}"
        if opc == 0:
            if immr == 0 and imms + 1 in (8, 16, 32):
                name = {8: "sxtb", 16: "sxth", 32: "sxtw"}[imms + 1]
                text = f"{name} {dst}, {reg_name(rn, False)}"
            elif imms == bits - 1 and immr:
                text = f"asr {dst}, {src}, #{immr}"
            elif imms < immr:
                text = f"sbfx {dst}, {src}, #{immr}, #{imms + 1}"
        elif opc == 2:
            if immr == 0 and imms + 1 in (8, 16, 32):
                name = {8: "uxtb", 16: "uxth", 32: "uxtw"}[imms + 1]
                text = f"{name} {dst}, {reg_name(rn, False)}"
            elif imms == bits - 1 and immr:
                text = f"lsr {dst}, {src}, #{immr}"
            elif immr == imms + 1:
                text = f"lsl {dst}, {src}, #{bits - immr}"
            elif imms < immr:
                text = f"ubfx {dst}, {src}, #{immr}, #{imms + 1}"
        else:
            if imms < immr:
                text = f"bfi {dst}, {src}, #{bits - immr}, #{imms + 1}"
            else:
                text = f"bfxil {dst}, {src}, #{immr}, #{imms + 1}"
        return Insn(text.split(" ")[0], text, _h_bitfield)
    if (w & 0x1F000000) == 0x1B000000 and ((w >> 15) & 1) == 0:
        sf = bool(w >> 31)
        rm = (w >> 16) & 31
        ra = (w >> 10) & 31
        rn = (w >> 5) & 31
        rd = w & 31
        sub = bool((w >> 15) & 1)
        mnemonic = "msub" if sub else "madd"
        if ra == 31 and not sub:
            mnemonic = "mul"
            text = f"mul {reg_name(rd, sf)}, {reg_name(rn, sf)}, {reg_name(rm, sf)}"
        else:
            text = f"{mnemonic} {reg_name(rd, sf)}, {reg_name(rn, sf)}, {reg_name(rm, sf)}, {reg_name(ra, sf)}"
        return Insn(mnemonic, text, _h_madd)
    if (w & 0x5FE00000) == 0x1AC00000:
        sf = bool(w >> 31)
        rm = (w >> 16) & 31
        opcode = (w >> 10) & 0x3F
        rn = (w >> 5) & 31
        rd = w & 31
        names = {2: "udiv", 3: "sdiv", 8: "lsl", 9: "lsr", 10: "asr", 11: "ror"}
        if opcode not in names:
            return Insn("udf", f"udf ; invalid data-processing 0x{w:08x}", _h_udf)
        mnemonic = names[opcode]
        if opcode in (8, 9, 10, 11):
            text = f"{mnemonic} {reg_name(rd, sf)}, {reg_name(rn, sf)}, {reg_name(rm, sf)}"
        else:
            text = f"{mnemonic} {reg_name(rd, sf)}, {reg_name(rn, sf)}, {reg_name(rm, sf)}"
        return Insn(mnemonic, text, _h_dp2)
    if (w & 0x1FE00000) == 0x1A800000 and ((w >> 29) & 1) == 0:
        sf = bool(w >> 31)
        op = (w >> 30) & 1
        rm = (w >> 16) & 31
        cond = (w >> 12) & 0xF
        op2 = (w >> 10) & 1
        rn = (w >> 5) & 31
        rd = w & 31
        base = ("csel", "csinc", "csinv", "csneg")[op * 2 + op2]
        if op == 0 and op2 == 1 and rn == 31:
            mnemonic = "cset"
            text = f"cset {reg_name(rd, sf)}, {COND_NAMES[cond ^ 1]}"
        elif op == 1 and op2 == 0 and rn == 31:
            mnemonic = "csetm"
            text = f"csetm {reg_name(rd, sf)}, {COND_NAMES[cond ^ 1]}"
        else:
            mnemonic = base
            text = (
                f"{base} {reg_name(rd, sf)}, {reg_name(rn, sf)}, "
                f"{reg_name(rm, sf)}, {COND_NAMES[cond]}"
            )
        return Insn(mnemonic, text, _h_csel)
    if (w & 0x1FE00000) == 0x1A400000 and ((w >> 29) & 1) == 1:
        sf = bool(w >> 31)
        op = (w >> 30) & 1
        rm = (w >> 16) & 31
        cond = (w >> 12) & 0xF
        immediate = bool((w >> 11) & 1)
        rn = (w >> 5) & 31
        mnemonic = "ccmp" if op else "ccmn"
        operand = f"#{(w >> 16) & 0x1F}" if immediate else reg_name(rm, sf)
        nzcv = f", #{(w & 0xF)}"
        text = f"{mnemonic} {reg_name(rn, sf)}, {operand}{nzcv}, {COND_NAMES[cond]}"
        return Insn(mnemonic, text, _h_ccmp)
    if (w & 0x3A000000) == 0x28000000 and ((w >> 26) & 1) == 0:
        opc = (w >> 30) & 3
        load = bool((w >> 22) & 1)
        kind = (w >> 23) & 7
        imm = sx((w >> 15) & 0x7F, 7)
        rt2 = (w >> 10) & 31
        rn = (w >> 5) & 31
        rt = w & 31
        if opc == 3 or (opc == 1 and not load):
            return Insn("udf", f"udf ; unsupported load/store pair 0x{w:08x}", _h_udf)
        size = 8 if opc == 2 else 4
        mnemonic = "ldp" if load else "stp"
        off = imm * size
        base = reg_name(rn, True, sp=True)
        first = reg_name(rt, size == 8 or opc == 1)
        second = reg_name(rt2, size == 8 or opc == 1)
        if kind == 1:
            text = f"{mnemonic} {first}, {second}, [{base}], #{off:#x}"
        elif kind == 3:
            text = f"{mnemonic} {first}, {second}, [{base}, #{off:#x}]!"
        else:
            text = f"{mnemonic} {first}, {second}, [{base}"
            text += f", #{off:#x}]" if off else "]"
        return Insn(mnemonic, text, _h_ldst_pair)
    if (w & 0x3B000000) == 0x39000000 and ((w >> 26) & 1) == 0:
        size = 1 << ((w >> 30) & 3)
        opc = (w >> 22) & 3
        offset = ((w >> 10) & 0xFFF) * size
        rn = (w >> 5) & 31
        rt = w & 31
        mnemonic, suffix = _ldst_names(size, opc)
        target = reg_name(rt, size == 8 or opc >= 2)
        base = reg_name(rn, True, sp=True)
        text = f"{mnemonic}{suffix} {target}, [{base}"
        text += f", #{offset:#x}]" if offset else "]"
        return Insn(mnemonic, text, _h_ldst_imm)
    if (w & 0x3B200C00) == 0x38200800 and ((w >> 26) & 1) == 0:
        size_log = (w >> 30) & 3
        size = 1 << size_log
        opc = (w >> 22) & 3
        rm = (w >> 16) & 31
        option = (w >> 13) & 7
        scaled = (w >> 12) & 1
        rn = (w >> 5) & 31
        rt = w & 31
        mnemonic, suffix = _ldst_names(size, opc)
        ext = ("uxtb", "uxth", "uxtw", "uxtx", "sxtb", "sxth", "sxtw", "sxtx")[option]
        operand = reg_name(rm, option == 3)
        if option in (2, 6):
            operand = reg_name(rm, False)
        if scaled:
            operand += f", lsl #{size_log}"
        else:
            operand += f", {ext}"
        text = (
            f"{mnemonic}{suffix} {reg_name(rt, size == 8 or opc >= 2)}, "
            f"[{reg_name(rn, True, sp=True)}, {operand}]"
        )
        return Insn(mnemonic, text, _h_ldst_reg)
    if (w & 0x3B200000) == 0x38000000 and ((w >> 26) & 1) == 0:
        size = 1 << ((w >> 30) & 3)
        opc = (w >> 22) & 3
        offset = sx((w >> 12) & 0x1FF, 9)
        op2 = (w >> 10) & 3
        rn = (w >> 5) & 31
        rt = w & 31
        mnemonic, suffix = _ldst_names(size, opc)
        target = reg_name(rt, size == 8 or opc >= 2)
        base = reg_name(rn, True, sp=True)
        if op2 == 0:
            mnemonic = mnemonic.replace("ldr", "ldur").replace("str", "stur")
            text = f"{mnemonic}{suffix} {target}, [{base}, #{offset:#x}]"
        elif op2 == 1:
            text = f"{mnemonic}{suffix} {target}, [{base}], #{offset:#x}"
        elif op2 == 3:
            text = f"{mnemonic}{suffix} {target}, [{base}, #{offset:#x}]!"
        else:
            text = f"{mnemonic}{suffix} {target}, [{base}, #{offset:#x}]?"
        return Insn(mnemonic, text, _h_ldst_unscaled)
    if (w & 0x3B000000) == 0x18000000 and ((w >> 26) & 1) == 0:
        opc = (w >> 30) & 3
        offset = sx((w >> 5) & 0x7FFFF, 19) << 2
        rt = w & 31
        mnemonic = ("ldr", "ldr", "ldrsw", "prfm")[opc]
        text = f"{mnemonic} {reg_name(rt, opc != 0)}, [pc, {offset:+#x}]"
        return Insn(mnemonic, text, _h_ldr_literal)
    if (w & 0x5FE00000) == 0x5AC00000:
        sf = bool(w >> 31)
        opcode = (w >> 10) & 0x3F
        rn = (w >> 5) & 31
        rd = w & 31
        names = {0: "rbit", 1: "rev16", 2: "rev32", 3: "rev", 4: "clz", 5: "cls"}
        if opcode not in names:
            return Insn("udf", f"udf ; invalid one-source 0x{w:08x}", _h_udf)
        mnemonic = names[opcode]
        return Insn(mnemonic, f"{mnemonic} {reg_name(rd, sf)}, {reg_name(rn, sf)}", _h_dp1)
    if (w & 0x1F000000) == 0x11000000:
        return Insn("udf", f"udf ; unhandled 0x{w:08x}", _h_udf)
    return Insn("udf", f"udf ; unimplemented 0x{w:08x}", _h_trap)


def _ldst_names(size: int, opc: int):
    if opc == 0:
        base = "str"
    elif opc == 1:
        base = "ldr"
    else:
        base = "ldrs"
    if size == 1:
        return base, "b"
    if size == 2:
        return base, "h"
    if size == 4:
        return (base, "") if opc != 2 else ("ldrsw", "")
    return base, ""
