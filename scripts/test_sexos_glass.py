"""Keep the standalone viewers in sync with the default editor theme."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
THEME = (ROOT / 'crates/foreplay-editor/src/theme.rs').read_text()
CSS = (ROOT / 'scripts/sexos-glass.css').read_text()


class GlassTests(unittest.TestCase):
    def test_glass_fills(self):
        for name, css in [('BG', 'glass'), ('CARD', 'card'), ('HOVER', 'hover'), ('ACTIVE', 'open')]:
            with self.subTest(name=name):
                spec = re.search(rf'SEXOS_GLASS_{name}:.*?premultiplied\(([^)]+)\)', THEME, re.S)
                r, g, b, alpha = map(int, spec[1].split(','))
                straight = [round(c * 255 / alpha) for c in (r, g, b)]
                fill = re.search(rf'--{css}: rgb\((\d+) (\d+) (\d+) / ([.\d]+)\)', CSS)
                self.assertEqual(list(map(int, fill.groups()[:3])), straight)
                self.assertAlmostEqual(float(fill[4]), alpha / 255, places=3)

    def test_palette(self):
        for name, css in [('ACCENT', 'accent'), ('TEXT_NORMAL', 'text'),
                          ('TEXT_MUTED', 'muted'), ('ACCENT_HOVER', 'highlight')]:
            spec = re.search(rf'STUDIO_OBSIDIAN_{name}:.*?from_rgb\(([^)]+)\)', THEME, re.S)
            rgb = ''.join(f'{int(c, 16):02x}' for c in spec[1].split(','))
            self.assertIn(f'--{css}: #{rgb}', CSS)

    def test_offline_templates(self):
        for template in ['motion/examples/snow_gait.html', 'terrain/examples/ecology_atlas.html',
                         'showcase/examples/winter/viewer.html']:
            source = (ROOT / 'crates' / ('foreplay-' + template)).read_text()
            self.assertEqual(source.count('/*GLASS*/'), 1)
        self.assertIn('prefers-reduced-transparency', CSS)
        self.assertIn(':focus-visible', CSS)


if __name__ == '__main__':
    unittest.main()
