"""Mistral 5 Nano output dialect tests: model-authored reasoning and tool-call streaming."""
from __future__ import annotations

import unittest

from serve.models import dialect_for
from serve.models.mistral5 import ARGS, CALLS, THINK_CLOSE, THINK_OPEN, Mistral5, Mistral5Parser


def event_view(items):
    return [
        (item.kind, item.text, None if item.call is None else (item.call.name, item.call.arguments))
        for item in items
    ]


class Mistral5DialectTest(unittest.TestCase):
    def test_dialect_is_registered_for_both_architecture_names(self):
        self.assertIsInstance(dialect_for("mistral5"), Mistral5)
        self.assertIsInstance(dialect_for("nemochonk"), Mistral5)
        self.assertEqual(Mistral5.think_open, THINK_OPEN)
        self.assertEqual(Mistral5.reasoning_close, THINK_CLOSE)

    def test_model_authored_reasoning_opener_is_removed(self):
        parser = Mistral5Parser(thinking=True)
        items = parser.feed(THINK_OPEN + "private reasoning" + THINK_CLOSE + "public answer")
        items += parser.finish()
        self.assertEqual(event_view(items), [
            ("reasoning", "private reasoning", None),
            ("content", "public answer", None),
        ])

    def test_partial_reasoning_opener_is_buffered_between_chunks(self):
        parser = Mistral5Parser(thinking=True)
        self.assertEqual(parser.feed(THINK_OPEN[:3]), [])
        items = parser.feed(THINK_OPEN[3:] + "thinking" + THINK_CLOSE + "answer")
        items += parser.finish()
        self.assertEqual(event_view(items), [
            ("reasoning", "thinking", None),
            ("content", "answer", None),
        ])

    def test_all_reasoning_opener_chunk_boundaries_are_equivalent(self):
        text = THINK_OPEN + "reasoning" + THINK_CLOSE + "answer"
        expected = [("reasoning", "reasoning", None), ("content", "answer", None)]
        for split in range(len(text) + 1):
            with self.subTest(split=split):
                parser = Mistral5Parser(thinking=True)
                items = parser.feed(text[:split])
                items += parser.feed(text[split:])
                items += parser.finish()
                grouped = []
                for item in items:
                    if grouped and grouped[-1][0] == item.kind:
                        grouped[-1] = (item.kind, grouped[-1][1] + item.text, None)
                    else:
                        grouped.append((item.kind, item.text, None))
                self.assertEqual(grouped, expected)

    def test_reasoning_can_be_disabled(self):
        parser = Mistral5Parser(thinking=False)
        items = parser.feed("direct answer") + parser.finish()
        self.assertEqual(event_view(items), [("content", "direct answer", None)])

    def test_tool_call_after_reasoning_is_streamed_and_decoded(self):
        parser = Mistral5Parser(thinking=True)
        text = (THINK_OPEN + "checking" + THINK_CLOSE + CALLS + "lookup" + ARGS
                + '{"query":"gfx900","limit":2}' + "tail")
        items = parser.feed(text) + parser.finish()
        calls = [item for item in items if item.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual((calls[0].call.name, calls[0].call.arguments),
                         ("lookup", {"query": "gfx900", "limit": 2}))
        self.assertEqual("".join(item.text for item in items if item.kind == "reasoning"), "checking")
        self.assertEqual("".join(item.text for item in items if item.kind == "content"), "tail")
        self.assertEqual([item.kind for item in items if item.kind in ("tool_start", "tool_call")],
                         ["tool_start", "tool_call"])


if __name__ == "__main__":
    unittest.main()
