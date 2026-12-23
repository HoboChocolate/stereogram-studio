"""python -m unittest discover tests

Builds a make-believe scene whose depth is known, photographs it from two
places, and checks that `glide` measures it back.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stereostudio import glide  # noqa: E402


def texture(seed, tint, h=480, w=900):
    r = np.random.default_rng(seed)
    n = cv2.GaussianBlur(r.normal(size=(h, w, 3)).astype(np.float32), (0, 0), 1.6)
    return np.clip(np.array(tint) + n / n.std() * 28, 0, 255).astype(np.uint8)


def scene(turn=0.0):
    """A far wall with two boxes in front: shifts of 6, 30 and 48 px."""
    back, one, two = texture(1, (150, 150, 90)), texture(2, (60, 80, 190)), texture(3, (70, 180, 90))
    views = []
    for eye in (0, 1):
        img = np.roll(back, -6 * eye, 1)[:, 100:740].copy()
        for tex, x, y, bw, bh, d in ((one, 120, 90, 150, 220, 30), (two, 380, 180, 130, 240, 48)):
            x -= d * eye
            img[y:y + bh, x:x + bw] = tex[:bh, :bw]
        views.append(img)
    if turn:
        h, w = views[1].shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), turn, 1)
        m[1, 2] += 5
        views[1] = cv2.warpAffine(views[1], m, (w, h), borderMode=cv2.BORDER_REFLECT)
    return views


class Glide(unittest.TestCase):
    def test_measures_known_depths(self):
        g = glide.build(*scene())
        self.assertFalse(g.swapped)
        self.assertTrue(g.sure)
        d = np.sort([np.median(g.dl[150:250, 150:220]), np.median(g.dl[250:350, 410:470])])
        wall = np.median(g.dl[20:60, 100:500])
        self.assertAlmostEqual(d[0] - wall, 24, delta=1.5)
        self.assertAlmostEqual(d[1] - wall, 42, delta=1.5)

    def test_notices_photos_given_backwards(self):
        l, r = scene()
        g = glide.build(r, l)
        self.assertTrue(g.swapped)
        self.assertTrue(g.sure)

    def test_keeps_the_order_when_told_to(self):
        l, r = scene()
        self.assertTrue(glide.build(r, l, a_is_left=True, keep_order=True).swapped is False)

    def test_straightens_a_tilted_shot(self):
        self.assertLess(glide.build(*scene(turn=1.5)).error, 0.6)

    def test_refuses_two_unrelated_photos(self):
        self.assertIsNone(glide.build(texture(5, (120,) * 3), texture(6, (120,) * 3)))

    def test_press_command(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [os.path.join(d, f"{n}.png") for n in "ab"]
            for p, img in zip(paths, scene()):
                cv2.imwrite(p, img)
            run = lambda *a: subprocess.run(
                [sys.executable, "-m", "stereostudio.cli", "press", "-o", os.path.join(d, "out"), "--", *a],
                capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            last = json.loads(run(*paths).stdout.splitlines()[-1])
            self.assertEqual(last["done"]["first"], "left")
            depth = cv2.imread(os.path.join(d, "out", "depth-left.png"), cv2.IMREAD_UNCHANGED)
            self.assertEqual(depth.shape, (last["done"]["h"], last["done"]["w"]))
            self.assertIn("single photo", run(paths[0]).stdout)


if __name__ == "__main__":
    unittest.main()
