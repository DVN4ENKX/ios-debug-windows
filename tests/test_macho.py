import unittest

from iosdebug.macho import CPU_TYPE_ARM64, MachOError, MachOImage
from iosdebug.memory import Memory

from tests.machobuilder import BASE, MachOBuilder


def hello_builder() -> MachOBuilder:
    builder = MachOBuilder("hello")
    builder.string("msg", "hello\n")
    builder.import_symbol("_puts")

    def body(asm):
        asm.stp(29, 30, 31, -16, mode="pre")
        asm.mov_reg(29, 31)
        asm.address(0, "msg")
        asm.call("stub:_puts")
        asm.ldp(29, 30, 31, 16, mode="post")
        asm.ret()

    builder.program(body)
    return builder


class MachOParseTests(unittest.TestCase):
    def setUp(self):
        self.builder = hello_builder()
        self.data = self.builder.build()
        self.image = MachOImage.from_bytes(self.data, "hello")

    def test_header(self):
        self.assertEqual(self.image.cputype, CPU_TYPE_ARM64)
        self.assertEqual(self.image.filetype, 2)
        self.assertEqual(self.image.platform, "iOS")
        self.assertEqual(self.image.min_os, "12.0.0")

    def test_segments(self):
        names = [segment.name for segment in self.image.segments]
        self.assertEqual(names, ["__PAGEZERO", "__TEXT", "__DATA", "__LINKEDIT"])
        text = self.image.segments[1]
        self.assertEqual(text.vmaddr, BASE)
        self.assertEqual(text.perm, "r-x")

    def test_sections(self):
        text = self.image.section("__text")
        self.assertIsNotNone(text)
        self.assertEqual(text.addr, BASE + 0x400)
        self.assertGreater(text.size, 0)
        stubs = self.image.section("__stubs")
        self.assertIsNotNone(stubs)
        self.assertEqual(stubs.size, 12)

    def test_entry(self):
        self.assertEqual(self.image.resolve_entry(), BASE + 0x400)

    def test_symbols(self):
        symbols = self.image.defined_symbols()
        self.assertIn("main", symbols.values())
        self.assertIn("_puts", self.image.import_names())

    def test_bindings(self):
        self.assertEqual(len(self.image.bindings), 1)
        binding = self.image.bindings[0]
        self.assertEqual(binding.name, "_puts")
        segment = self.image.segments[2]
        self.assertTrue(segment.vmaddr <= binding.address < segment.vmaddr + segment.vmsize)

    def test_map_into_memory(self):
        memory = Memory()
        self.image.map_into(memory)
        entry = self.image.resolve_entry()
        self.assertTrue(memory.is_mapped(entry, 4))
        self.assertNotEqual(memory.read_u32(entry), 0)

    def test_dylib(self):
        self.assertIn("/usr/lib/libSystem.B.dylib", self.image.dylibs)


class MachOErrorTests(unittest.TestCase):
    def test_garbage(self):
        with self.assertRaises(MachOError):
            MachOImage.from_bytes(b"not a mach-o file at all")

    def test_short(self):
        with self.assertRaises(MachOError):
            MachOImage.from_bytes(b"\xcf\xfa\xed\xfe")


if __name__ == "__main__":
    unittest.main()
