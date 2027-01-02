import json
import sys
import unittest
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server


def png(height=40, width=50):
    return cv2.imencode(".png", np.zeros((height, width, 3), np.uint8))[1].tobytes()


def decode(codes, shape):
    flat = np.zeros(shape[0] * shape[1], bool)
    for start, length in zip(codes[::2], codes[1::2]):
        flat[start:start + length] = True
    return flat.reshape(shape)


class EncodingTests(unittest.TestCase):
    def test_masks_survive_encoding(self):
        ring = np.zeros((40, 50), bool)
        ring[5:30, 5:45] = True
        ring[12:20, 15:30] = False
        for mask in (ring, np.zeros((3, 5), bool), np.ones((6, 5), bool)):
            np.testing.assert_array_equal(decode(server.encode(mask), mask.shape), mask)


class PredictionTests(unittest.TestCase):
    def test_low_confidence_objects_are_removed(self):
        masks = np.zeros((2, 40, 50), bool)
        masks[0, 1:20, 4:31] = True
        masks[1, 10:40, 24:50] = True
        result = SimpleNamespace(
            orig_shape=(40, 50),
            masks=SimpleNamespace(data=masks),
            boxes=SimpleNamespace(conf=np.array([0.70, 0.21])),
        )
        model = SimpleNamespace(predict=lambda **options: [result])
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        modules = {"torch": torch, "ultralytics": SimpleNamespace(YOLO=None)}
        with patch.dict(sys.modules, modules), patch.object(server, "MODEL", model):
            objects = server.run(png())
        self.assertEqual(len(objects), 1)
        np.testing.assert_array_equal(decode(objects[0]["runs"], (40, 50)), masks[0])

    def test_invalid_images_are_rejected(self):
        modules = {"torch": SimpleNamespace(), "ultralytics": SimpleNamespace(YOLO=None)}
        with patch.dict(sys.modules, modules):
            for data in (b"", b"not an image", png(10, 2049)):
                with self.assertRaises(ValueError):
                    server.run(data)


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.http = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.http.address = f"127.0.0.1:{self.http.server_port}"
        self.http.ready = True
        Thread(target=self.http.serve_forever, daemon=True).start()
        quiet = patch.object(server.Handler, "log_message", lambda *args: None)
        quiet.start()
        self.addCleanup(quiet.stop)
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)

    def call(self, method, path, body=None, **changes):
        headers = {
            "Origin": "http://" + self.http.address,
            "X-ParticleLens": "studio",
            "Content-Type": "image/png",
            **changes,
        }
        connection = HTTPConnection("127.0.0.1", self.http.server_port, timeout=5)
        connection.request(method, path, body, headers)
        response = connection.getresponse()
        data = response.read()
        connection.close()
        return response.status, data

    def test_status_and_prediction(self):
        self.assertEqual(json.loads(self.call("GET", "/api/status")[1]), {"ready": True})
        found = [{"runs": [3, 4], "confidence": 0.9}]
        with patch.object(server, "run", return_value=found):
            status, data = self.call("POST", "/api/predict", png())
        self.assertEqual((status, json.loads(data)), (200, {"objects": found}))

    def test_other_websites_cannot_use_the_model(self):
        with patch.object(server, "run") as run:
            self.assertEqual(self.call("POST", "/api/predict", png(), Origin="http://example.com")[0], 403)
            self.assertEqual(self.call("GET", "/api/status", Host="example.com")[0], 403)
            run.assert_not_called()

    def test_missing_weights_are_reported(self):
        self.http.ready = False
        self.assertEqual(self.call("POST", "/api/predict", png())[0], 503)


if __name__ == "__main__":
    unittest.main()
