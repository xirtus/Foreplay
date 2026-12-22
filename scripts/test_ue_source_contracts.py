import unittest
from ue_source_contracts import automation, module, debug, describe, portable_pdb


class SourceContracts(unittest.TestCase):
    def test_declarations_only_outside_comments_or_strings(self):
        source = r'''
// IMPLEMENT_SIMPLE_AUTOMATION_TEST(Ignored, "Something", 0)
const char *x = "IMPLEMENT_SIMPLE_AUTOMATION_TEST(Ignored,";
IMPLEMENT_SIMPLE_AUTOMATION_TEST(First, "Example.Travel", 0)
bool First::RunTest(const FString& p) {
  if (Check()) { TestEqual(TEXT("}"), 1, 1); }
  /* TestTrue("", 1); */ return Report();
}
IMPLEMENT_COMPLEX_AUTOMATION_TEST(Next, TEXT("Example.Save"), 0);
bool Next::RunTest() { TestTrue("ok", true); return true; }
'''
        one, two = automation(source)
        self.assertEqual(one['contract'], 'Example.Travel')
        self.assertEqual(one['run_test'], dict(Check=1, TestEqual=1, TEXT=1, Report=1))
        self.assertEqual(two['contract'], 'Example.Save')
        self.assertEqual(two['run_test'], dict(TestTrue=1))
        self.assertEqual(two['variant'], 'COMPLEX')
        self.assertIsNone(automation('IMPLEMENT_SIMPLE_AUTOMATION_TEST(M, Dynamic(), 1)')[0]['contract'])

    def test_portable_identity_and_bounds(self):
        import struct
        data = (b'BSJB' + bytes(8) + struct.pack('<I4sHHII', 4, b'PDB\0', 0, 1, 40, 20)
                + b'#Pdb\0\0\0\0' + bytes(range(20)))
        self.assertEqual(portable_pdb(data)['debug'], ['03020100-0504-0706-0809-0A0B0C0D0E0F', 1])
        for i in range(len(data)):
            with self.assertRaises(ValueError, msg=str(i)):
                portable_pdb(data[:i])

    def test_summary_identity_and_counts(self):
        dll = module("""Format: COFF-x86-64
Import {
  Name: SceneGraph.dll
  Symbol: GetScene (10)
}
Export {
  Name: LoadScene
}
  PDBGUID: {AA-BB}
  PDBAge: 1
""")
        pdb = debug("GUID: {aa-bb}\nAge: 1\nHas Types: true")
        files = {'a.dll': (4, '123'), 'b.pdb': (2, '123')}
        rows = {'a.dll': dict(sha256='123', **dll), 'b.pdb': dict(sha256='123', **pdb)}
        counts = describe(rows, files)['counts']
        for key in ('modules_matching_packaged_pdb', 'dlls', 'pdbs', 'export_entries',
                    'observed_import_symbols', 'pdbs_with_types'):
            self.assertEqual(counts[key], 1, key)
        rows['b.pdb']['debug'][1] = 2
        self.assertEqual(describe(rows, files)['counts']['modules_matching_packaged_pdb'], 0)
        rows['a.dll']['sha256'] = '456'
        with self.assertRaises(ValueError):
            describe(rows, files)
        with self.assertRaises(ValueError):
            describe({}, files)
        with self.assertRaises(ValueError):
            module('Format: data')
        with self.assertRaises(ValueError):
            debug('Empty')
