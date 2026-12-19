from http.client import HTTPConnection
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from falhv2 import cli, reference_ui as ui
from falhv2.register_reference import encode_pair


class ReferenceCommandsTests(unittest.TestCase):
    def test_serve_uses_global_config_and_custom_port(self):
        with patch.object(ui, "main", return_value=0) as serve:
            self.assertEqual(cli.main(["--config=robot.yaml", "reference-serve", "--port", "19000"]), 0)
            serve.assert_called_once_with(["--config", "robot.yaml", "--port", "19000"],
                                          prog="falhv2 reference-serve")

    def test_offline_registration_preserves_raw_query(self):
        with patch("falhv2.register_reference.main", return_value=0) as register:
            for query in [["杯子 "], ["--query", "杯子 "]]:
                args = ["register-reference", *query, "--pair", "rgb.png", "mask.png", "--config", "a.yaml"]
                self.assertEqual(cli.main(args), 0)
                self.assertEqual(register.call_args.args[0], [
                    "--config", "a.yaml", "--query", "杯子 ", "--pair", "rgb.png", "mask.png",
                ])


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, FALHV2_REFERENCE_DIR=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        self.app = ui.Studio(ui.load_config(select_maps=False))
        self.app.encoder = Mock()
        self.app.encoder.encode.return_value = np.array([[3., 4.]])
        self.rgb = np.zeros((7, 9, 3), np.uint8)
        self.rgb[2:5, 3:6, 0] = 255
        self.data = dict(image=ui.png(self.rgb), mask=ui.png(self.rgb[:, :, 0]))

    def stage(self):
        return self.app.encode(self.data)["token"]

    def test_export_can_be_used_by_cli(self):
        with ZipFile(BytesIO(ui.export_pair(self.data))) as archive:
            archive.extractall(self.root)
        with Image.open(self.root / "mask.png") as mask:
            self.assertEqual(mask.mode, "L")
        encode_pair(self.app.encoder, self.root / "rgb.png", self.root / "mask.png")
        rgb, masks = self.app.encoder.encode.call_args.args
        np.testing.assert_array_equal(rgb, self.rgb)
        np.testing.assert_array_equal(masks, self.rgb[None, :, :, 0] > 0)
        self.assertEqual(masks.dtype, bool)

    def test_staging_exact_name_and_append(self):
        a, b = self.stage(), self.stage()
        query = "纸杯 "
        self.assertFalse(self.app.library({})["rows"])
        data = dict(query=query, positive=[a, b], negative=[], threshold=0.83)
        self.app.save(data)
        with self.assertRaises(ValueError):
            self.app.save(dict(data, append=True))
        self.app.save(dict(query=query, positive=[], negative=[self.stage()], append=True))
        self.assertIsNone(ui.bank.lookup("纸杯", self.app.cfg.textregion))
        ref = ui.bank.lookup(query, self.app.cfg.textregion)
        self.assertEqual(ref.threshold, .83)
        np.testing.assert_allclose(ref.features, [[.6, .8], [.6, .8]])
        np.testing.assert_allclose(ref.negatives, [[.6, .8]])
        (self.root / "bad.npz").write_bytes(b"broken")
        info = self.app.library({})
        self.assertEqual(info["skipped"], 1)
        self.assertEqual(info["rows"], [dict(query=query, positive=2, negative=1, threshold=.83)])

    def test_failed_save_retains_staging_and_never_overwrites(self):
        a, b = self.stage(), self.stage()
        request = dict(query="杯", positive=[a], negative=[])
        for change in [dict(positive=[], negative=[b]), dict(negative=[a]), dict(query=" "),
                       dict(append=True), dict(threshold=1.1), dict(negative=["missing"])]:
            with self.assertRaises(ValueError):
                self.app.save(dict(request, **change))
        self.app.save(request)
        with self.assertRaises(FileExistsError):
            self.app.save(dict(request, positive=[b]))
        self.app.save(dict(request, positive=[b], append=True))
        self.assertEqual(self.app.library({})["rows"][0]["positive"], 2)

    def test_bad_masks_and_coordinates(self):
        for mask in [np.zeros((7, 9)), np.ones((7, 9)), np.full((6, 9), 255)]:
            with self.assertRaises(ValueError):
                self.app.encode(dict(self.data, mask=ui.png(mask.astype(np.uint8))))
        for coords in [[], [0, -1], [9, 7], [1, 1, 1, 2], ["a", 0]]:
            with self.assertRaises(ValueError):
                self.app.select(dict(self.data, coords=coords))
        self.app.encoder.encode.assert_not_called()

    def test_discard_and_expiration(self):
        a, b = self.stage(), self.stage()
        self.app.discard(dict(token=a))
        with self.assertRaises(ValueError):
            self.app.save(dict(query="杯", positive=[a], negative=[]))
        with patch.object(ui, "monotonic", return_value=float("inf")):
            with self.assertRaises(ValueError):
                self.app.save(dict(query="杯", positive=[b], negative=[]))
        self.assertEqual(self.app.library({})["rows"], [])

    def test_http_origin_and_content(self):
        server = ui.ThreadingHTTPServer(("127.0.0.1", 0), ui.Handler)
        self.addCleanup(server.server_close)
        server.studio = self.app
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        client = HTTPConnection(*server.server_address, timeout=3)
        self.addCleanup(client.close)
        headers = {"Content-Type": "application/json", "X-Reference-UI": "1"}
        for change in [{"Origin": "http://other.invalid"}, {"Host": "other.invalid"}, {"X-Reference-UI": ""}]:
            client.request("POST", "/api/camera", "{}", dict(headers, **change))
            self.assertEqual(client.getresponse().status, 403)
        client.request("POST", "/api/library", "{}", headers)
        self.assertEqual(json.load(client.getresponse())["rows"], [])
        for path in ["/", "/reference.js", "/reference.css"]:
            client.request("GET", path)
            self.assertEqual(client.getresponse().status, 200)
