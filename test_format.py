"""Unit checks with made-up strings only. Does not require the dataset."""
import unittest
from verify_bundle import check


class FormatChecks(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(check(b'TreeID,Z,D\na,0.6,.22\na,1.3,.19\na,2,.16\n', 'D', {'a'}), 3)
        self.assertEqual(check(b'TreeID,Z,whorl_number\na,1.009,1\na,1.87,2\n', 'whorl_number', {'a'}), 2)

    def test_reject_malformed(self):
        for s in ['a,0.6,0.2', 'a,0.6,0.2\na,2,0.2', 'a,0.6,0.2\na,0.6,0.2',
                  'a,0.6,nan', 'a,1.3,0.2', 'a,0.6,-1', 'a,0.6', 'b,0.6,0.2', '']:
            with self.subTest(s=s), self.assertRaises(ValueError):
                check(('TreeID,Z,D\n' + s).encode(), 'D', {'a'})
        for s in ['a,0.3,2', 'a,1.4,1\na,0.6,2', 'a,0.5,1\na,0.7,1', 'a,inf,1']:
            with self.subTest(s=s), self.assertRaises(ValueError):
                check(('TreeID,Z,whorl_number\n' + s).encode(), 'whorl_number', {'a'})
        with self.assertRaises(ValueError):
            check(b'TreeID,z,D\na,0.6,0.4\n', 'D', {'a'})
        with self.assertRaises(ValueError):
            check(b'TreeID,Z,whorl_number\na,0.7,1\n', 'whorl_number', {'a', 'b'})


if __name__ == '__main__':
    unittest.main()
