import io
import unittest

from iosdebug.arm64 import BreakpointTrap, CPU, decode
from iosdebug.memory import Memory

from tests import mini_asm as a

BASE = 0x100000000
STACK = 0x700000000000


def make_cpu(words, data_addr=0x3000):
    mem = Memory()
    mem.map(BASE, 0x4000, "rwx", "text")
    for index, word in enumerate(words):
        mem.write_u32(BASE + index * 4, word)
    mem.map(STACK - 0x4000, 0x4000, "rw-", "stack")
    mem.map(data_addr & ~0xFFF, 0x1000, "rw-", "data")
    cpu = CPU(mem)
    cpu.pc = BASE
    cpu.sp = STACK - 0x100
    return cpu


class ArithmeticTests(unittest.TestCase):
    def test_mov_and_add(self):
        cpu = make_cpu([a.movz(0, 40), a.add_imm(0, 0, 2), a.ret()])
        cpu.step()
        cpu.step()
        self.assertEqual(cpu.x[0], 42)

    def test_sub_flags(self):
        cpu = make_cpu([a.movz(0, 5), a.cmp_imm(0, 7)])
        cpu.step()
        cpu.step()
        self.assertEqual((cpu.n, cpu.z, cpu.c, cpu.v), (1, 0, 0, 0))

    def test_add_carry_flag(self):
        cpu = cpu = make_cpu([a.movn(0, 0), a.add_imm(0, 0, 1, setflags=True)])
        cpu.step()
        cpu.step()
        self.assertEqual(cpu.c, 1)
        self.assertEqual(cpu.z, 1)
        self.assertEqual(cpu.x[0], 0)

    def test_sum_loop(self):
        words = [
            a.movz(0, 0),
            a.movz(1, 1),
            a.add_reg(0, 0, 1),
            a.add_imm(1, 1, 1),
            a.cmp_imm(1, 10),
            a.bcond(13, -12),
            a.ret(),
        ]
        cpu = make_cpu(words)
        for _ in range(200):
            if cpu.pc == BASE + 6 * 4:
                break
            cpu.step()
        self.assertEqual(cpu.x[0], 55)
        self.assertEqual(cpu.x[1], 11)

    def test_wide_moves(self):
        cpu = make_cpu(
            [
                a.movz(0, 0x1234, 16),
                a.movk(0, 0x5678, 32),
                a.movn(1, 0),
                a.mov_reg(2, 0),
                a.ret(),
            ]
        )
        for _ in range(4):
            cpu.step()
        self.assertEqual(cpu.x[0], 0x567812340000)
        self.assertEqual(cpu.x[1], 0xFFFFFFFFFFFFFFFF)
        self.assertEqual(cpu.x[2], 0x567812340000)


class BitfieldTests(unittest.TestCase):
    def run_one(self, word, x0=None, sp=STACK - 0x100):
        cpu = make_cpu([word, a.ret()])
        if x0 is not None:
            cpu.x[0] = x0
        cpu.step()
        return cpu

    def test_uxtb(self):
        cpu = self.run_one(a.uxtb(1, 0), 0x1FF)
        self.assertEqual(cpu.x[1], 0xFF)

    def test_sxtb(self):
        cpu = self.run_one(a.sxtb(1, 0, sf=True), 0xFF)
        self.assertEqual(cpu.x[1], 0xFFFFFFFFFFFFFFFF)

    def test_sxtw(self):
        cpu = self.run_one(a.sxtw(1, 0), 0x80000000)
        self.assertEqual(cpu.x[1], 0xFFFFFFFF80000000)

    def test_lsl_lsr_asr(self):
        cpu = make_cpu([a.lsl_imm(1, 0, 4), a.lsr_imm(2, 1, 8), a.asr_imm(3, 2, 4)])
        cpu.x[0] = 0x1234
        for _ in range(3):
            cpu.step()
        self.assertEqual(cpu.x[1], 0x12340)
        self.assertEqual(cpu.x[2], 0x123)
        self.assertEqual(cpu.x[3], 0x12)


class MemoryTests(unittest.TestCase):
    def test_store_and_load(self):
        cpu = make_cpu(
            [
                a.movz(1, 0x3000),
                a.movz(0, 0x1234),
                a.str(0, 1),
                a.ldr(2, 1),
                a.ldrb(3, 1),
                a.ldrh(4, 1),
                a.ret(),
            ]
        )
        for _ in range(4):
            cpu.step()
        self.assertEqual(cpu.mem.read_u64(0x3000), 0x1234)
        self.assertEqual(cpu.x[2], 0x1234)
        cpu.step()
        self.assertEqual(cpu.x[3], 0x34)
        cpu.step()
        self.assertEqual(cpu.x[4], 0x1234)

    def test_stack_pair_writeback(self):
        cpu = make_cpu(
            [
                a.stp(29, 30, 31, -16, mode="pre"),
                a.movz(0, 0xAA),
                a.str(0, 31, 8),
                a.ldp(29, 30, 31, 16, mode="post"),
                a.ret(),
            ]
        )
        cpu.x[29] = 0x1111
        cpu.x[30] = 0x2222
        start_sp = cpu.sp
        cpu.step()
        self.assertEqual(cpu.mem.read_u64(cpu.sp), 0x1111)
        self.assertEqual(cpu.mem.read_u64(cpu.sp + 8), 0x2222)
        cpu.step()
        cpu.step()
        cpu.step()
        self.assertEqual(cpu.sp, start_sp)

    def test_sign_extending_load(self):
        cpu = make_cpu([a.movz(1, 0x3000), a.ldrsw(0, 1), a.ret()])
        cpu.mem.write_u32(0x3000, 0xFFFFFFFF)
        cpu.step()
        cpu.step()
        self.assertEqual(cpu.x[0], 0xFFFFFFFFFFFFFFFF)

    def test_load_literal(self):
        cpu = make_cpu([a.ldr_literal(0, 8, size=4), a.ret(), 0xDEADBEEF])
        cpu.step()
        self.assertEqual(cpu.x[0], 0xDEADBEEF)


class ControlFlowTests(unittest.TestCase):
    def test_call_and_return(self):
        words = [
            a.movz(0, 7),
            a.bl(8),
            a.ret(),
            a.add_imm(0, 0, 1),
            a.ret(),
        ]
        cpu = make_cpu(words)
        cpu.step()
        cpu.step()
        self.assertEqual(cpu.x[30], BASE + 8)
        self.assertEqual(cpu.pc, BASE + 12)
        cpu.step()
        self.assertEqual(cpu.x[0], 8)
        cpu.step()
        self.assertEqual(cpu.pc, BASE + 8)

    def test_conditional_select(self):
        cpu = make_cpu(
            [
                a.movz(0, 0),
                a.movz(1, 10),
                a.movz(2, 20),
                a.cmp_imm(0, 0),
                a.csel(3, 1, 2, 0),
                a.csel(4, 1, 2, 1),
                a.cset(5, 0),
                a.ret(),
            ]
        )
        for _ in range(7):
            cpu.step()
        self.assertEqual(cpu.x[3], 10)
        self.assertEqual(cpu.x[4], 20)
        self.assertEqual(cpu.x[5], 1)

    def test_division(self):
        cpu = make_cpu(
            [
                a.movn(0, 6),
                a.movz(1, 2),
                a.sdiv(2, 0, 1),
                a.udiv(3, 0, 1),
                a.ret(),
            ]
        )
        for _ in range(4):
            cpu.step()
        self.assertEqual(cpu.x[2], 0xFFFFFFFFFFFFFFFD)
        self.assertEqual(cpu.x[3], 0x7FFFFFFFFFFFFFFC)

    def test_brk_trap(self):
        cpu = make_cpu([a.brk(3)])
        with self.assertRaises(BreakpointTrap) as ctx:
            cpu.step()
        self.assertEqual(ctx.exception.imm, 3)

    def test_tbz(self):
        words = [
            a.movz(0, 2),
            a.tbz(0, 0, 12),
            a.movz(1, 5),
            a.ret(),
            a.movz(1, 9),
            a.ret(),
        ]
        cpu = make_cpu(words)
        cpu.step()
        cpu.step()
        self.assertEqual(cpu.pc, BASE + 16)


class DecoderTests(unittest.TestCase):
    def test_known_encodings(self):
        cases = {
            0xD503201F: "nop",
            0xD65F03C0: "ret",
            0xA9BF7BFD: "stp",
            0xF9400020: "ldr",
            0xD2800020: "movz",
            0x1A9F07E0: "cset",
            0x9AC20C00: "sdiv",
            0x1AC20800: "udiv",
            0x93407C20: "sxtw",
            0xD37DF020: "lsl",
            0x54000040: "b",
            0x14000001: "b",
            0x94000002: "bl",
            0x91001420: "add",
        }
        for word, mnemonic in cases.items():
            insn = decode(word)
            self.assertEqual(insn.mnemonic.split(".")[0], mnemonic, insn.text)

    def test_unsupported_decodes_as_trap(self):
        from iosdebug.arm64 import Insn

        insn = decode(0x4C000000)
        self.assertEqual(insn.mnemonic, "udf")
        self.assertTrue(insn.text.startswith("udf"))


if __name__ == "__main__":
    unittest.main()
