import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

import cv2 as cv
import numpy as np

from benchmark import scene, measure, run
from lab import export
from vision import board, corners, rectify, analyze, Tracker, lens_maps, fit_lens


class LabTests(unittest.TestCase):
    def test_marker_loss(self):
        img = board()
        img[:150, :150] = 255
        with self.assertRaises(ValueError):
            corners(img)

    def test_print_layout(self):
        image = np.full((1200, 1560, 3), 255, np.uint8)
        for cell in ElementTree.parse(Path(__file__).with_name("board.svg")).getroot():
            if cell.tag.endswith("rect") and "x" in cell.attrib:
                x, y = [round(float(cell.get(k))*6) for k in ("x", "y")]
                image[y:y+20, x:x+20] = 0
        np.testing.assert_allclose(corners(image), [[180,180],[1380,180],[1380,1020],[180,1020]], atol=2)

    def test_manual_degenerate(self):
        with self.assertRaises(ValueError):
            rectify(board(), [[0, 0], [100, 100], [0, 100], [100, 0]])

    def test_perspective(self):
        frame = scene(4, 30, 1, 1)
        truth = [56, 26]
        corrected = measure(frame, True, True)
        self.assertLess(max(abs(corrected-truth)), 1)
        self.assertLess(sum(abs(corrected-truth)), sum(abs(measure(frame, False)-truth)))

    def test_multi(self):
        frame = scene(demo=True)
        roi = rectify(frame, corners(frame))
        for mode in ["Balanced", "Otsu", "Canny", "Adaptive"]:
            shapes, _ = analyze(roi, mode)
            self.assertEqual(sum(not s.reason for s in shapes), 2, mode)
        shapes, _ = analyze(roi, "Balanced", True)
        self.assertEqual(len(shapes), 5)
        self.assertAlmostEqual(max(s.diameter for s in shapes if s.circularity > .8), 27.5, delta=.6)

    def test_tracking(self):
        tracker = Tracker()
        def sample(dx):
            img = np.full((400, 600, 3), 255, np.uint8)
            for x in [30, 200]:
                cv.rectangle(img, (x+dx, 100), (x+dx+70, 180), (0,0,0), -1)
            shapes, _ = analyze(img)
            tracker.update(shapes)
            return [s.uid for s in shapes]
        self.assertEqual(sample(0), [1,2])
        tracker.update([])
        self.assertEqual(sample(12), [1,2])
        for _ in range(6):
            tracker.update([])
        self.assertEqual(sample(12), [3,4])

    def test_reject_fragment(self):
        img = np.full((400, 600, 3), 255, np.uint8)
        for x in [0, 200, 270]:
            cv.circle(img, (x, 160), 45, (0,0,0), -1)
        shapes, _ = analyze(img, particles=True)
        self.assertEqual({s.reason for s in shapes}, {"border", "merged?"})

    def test_export(self):
        with TemporaryDirectory() as tmp:
            img = scene(demo=True)
            plane = rectify(img, corners(img))
            shapes, _ = analyze(plane, "Balanced", True)
            folder = Path(tmp)
            export(folder, shapes, plane, {})
            data = json.loads((folder/"report.json").read_text())
            self.assertEqual(sum(data["counts"]), 5)
            self.assertTrue((folder/"distribution.png").exists())

    def test_manifest_keeps_failures(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, frame in [("one", scene()), ("empty", board())]:
                cv.imencode(".png", frame)[1].tofile(folder/(name+".png"))
            manifest = folder/"test.csv"
            manifest.write_text("image,long_mm,short_mm\none.png,56,26\nempty.png,56,26\n")
            report = run(folder, manifest)
            self.assertEqual(report["balanced"]["accepted"], 1)
            self.assertEqual(report["balanced"]["attempts"], 2)
            with (folder/"trials.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 6)

    def test_lens(self):
        with self.assertRaises(ValueError):
            fit_lens([])
        k = np.array([[500.,0,320],[0,500,240],[0,0,1]])
        maps = lens_maps(dict(size=(640,480), k=k, dist=np.zeros(5)))
        image = board()[:480,:640]
        np.testing.assert_array_equal(cv.remap(image, *maps, cv.INTER_LINEAR), image)

    def test_chessboard_fit(self):
        pattern = ((np.indices((7, 10)).sum(0) % 2)*255).astype(np.uint8)
        pattern = cv.resize(pattern, (800,560), interpolation=cv.INTER_NEAREST)
        world = np.float32([[-5,-3.5,0],[5,-3.5,0],[5,3.5,0],[-5,3.5,0]])
        k = np.array([[690.,0,320],[0,690.,240],[0,0,1.]])
        src = np.float32([[0,0],[800,0],[800,560],[0,560]])
        def images():
            for i in range(10):
                rotation = np.array([.25*np.sin(i),.32*np.cos(i),.08*(i-5)])
                t = np.array([np.sin(i),.5*np.cos(i),17.+i%3])
                dst = cv.projectPoints(world, rotation, t, k, np.zeros(5))[0]
                view = cv.warpPerspective(pattern, cv.getPerspectiveTransform(src,dst),
                                          (640,480), borderValue=255)
                yield cv.cvtColor(view,cv.COLOR_GRAY2BGR)
        profile = fit_lens(images())
        self.assertLess(profile["rms"], .6)
        self.assertAlmostEqual(profile["k"][0,0], 690, delta=40)
