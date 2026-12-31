"""Mistral 5 image marker expansion: [IMG] is a standalone marker and pictures may be adjacent."""
import unittest

from serve.models.mistral5 import Mistral5
from serve.service import Service


class Tokenizer:
    """A minimal tokenizer that distinguishes the special image marker from literal text."""

    def encode(self, text, parse_special=True):
        if text != "[IMG]":
            raise ValueError(f"Unexpected token text: {text}")
        return [101] if parse_special else [102]


class Mistral5VisionTest(unittest.TestCase):
    def setUp(self):
        self.service = Service.__new__(Service)
        self.service.tok = Tokenizer()
        self.service.dialect = Mistral5()

    def test_image_marker_has_no_vision_start_prefix(self):
        self.assertEqual(self.service.dialect.image_pad, "[IMG]")
        self.assertEqual(self.service.dialect.image_start, "")

    def test_adjacent_images_expand_to_their_own_embedding_rows(self):
        ids = [7, 101, 101, 8]
        expanded = self.service._expand_images(ids, [2, 3])
        self.assertEqual(expanded, [7, 101, 101, 101, 101, 101, 8])

    def test_images_separated_by_text_keep_their_order(self):
        ids = [7, 101, 8, 101, 9]
        expanded = self.service._expand_images(ids, [2, 3])
        self.assertEqual(expanded, [7, 101, 101, 8, 101, 101, 101, 9])


if __name__ == "__main__":
    unittest.main()
