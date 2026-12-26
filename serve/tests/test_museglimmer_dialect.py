"""The Muse Glimmer dialect: the pack's ATEM template rendered with its bos token, the effort levels, and the channel
reply parsed into reasoning, content and ATEM tool calls. Text only: no engine, no pack."""
from __future__ import annotations

import unittest
from pathlib import Path

from serve.models import dialect_for
from serve.models.museglimmer import EOM, EOT, MSG, MuseGlimmer, MuseGlimmerParser, atem_arguments

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "museglimmer_chat_template.jinja").read_text(encoding="utf-8")


def events(events):
    return [(e.kind, e.text, None if e.call is None else (e.call.name, e.call.arguments)) for e in events]


class MuseGlimmerTemplateTest(unittest.TestCase):
    def setUp(self):
        self.d = dialect_for("muse-glimmer")

    def test_the_dialect_is_registered_for_both_names(self):
        self.assertIsInstance(self.d, MuseGlimmer)
        self.assertIsInstance(dialect_for("museglimmer"), MuseGlimmer)
        self.assertEqual(self.d.stop_texts, (EOT, "<|end_of_text|>"))
        self.assertEqual(self.d.image_pad, "<|patch|>")

    def test_the_template_renders_the_atep_system_and_the_generation_prompt(self):
        tpl = self.d.template(TEMPLATE)
        kw = self.d.template_kwargs({})
        text = tpl.render([{"role": "user", "content": "Hi"}], tools=None, add_generation_prompt=True, **kw)
        self.assertTrue(text.startswith("<|begin_of_text|><|start|>system" + MSG))
        self.assertIn("Reasoning strength: 32.", text)          # the template's default effort: medium
        self.assertIn("<|start|>user" + MSG + "Hi<|eot|>", text)
        self.assertTrue(text.endswith("<|start|>assistant"))

    def test_reasoning_effort_maps_to_the_templates_levels(self):
        self.assertEqual(self.d.effort_level("minimal"), "low")
        self.assertEqual(self.d.effort_level("max"), "xhigh")
        kw = self.d.template_kwargs({"enable_thinking": False})
        self.assertEqual(kw["reasoning_effort"], "low")
        text = self.d.template(TEMPLATE).render([{"role": "user", "content": "Hi"}], tools=None,
                                                add_generation_prompt=True, **kw)
        self.assertIn("Reasoning strength: 8.", text)           # low
        with self.assertRaises(ValueError):
            self.d.effort_level(3)

    def test_thinking_is_kept_in_the_prompt_when_the_client_asks(self):
        msgs = [{"role": "user", "content": "Hi"},
                {"role": "assistant", "reasoning_content": "hmm", "content": "Hello"}]
        text = self.d.template(TEMPLATE).render(msgs, tools=None, add_generation_prompt=True, **self.d.template_kwargs({}))
        self.assertIn(" to=self" + MSG + "hmm" + EOM, text)
        self.assertIn(" to=user" + MSG + "Hello" + EOT, text)

    def test_the_forced_opening_opens_the_tool_channel(self):
        self.assertEqual(self.d.forced_opening("get_time"), " to=get_time" + MSG +
                         "<atem:function_calls>\n<atem:invoke name=\"get_time\">\n")


class MuseGlimmerParserTest(unittest.TestCase):
    def feed(self, text, chunks=1, thinking=True, tools=None):
        p = MuseGlimmerParser(thinking=thinking, tools=tools)
        out = []
        step = max(1, len(text) // chunks)
        for i in range(0, len(text), step):
            out += p.feed(text[i:i + step])
        return events(out + p.finish())

    def test_reasoning_then_answer(self):
        text = " to=self" + MSG + "thinking about it" + EOM + "<|start|>assistant to=user" + MSG + "Hello!" + EOT
        self.assertEqual(self.feed(text), [("reasoning", "thinking about it", None), ("content", "Hello!", None)])

    def test_streaming_splits_the_same_text_into_the_same_kinds(self):
        text = " to=self" + MSG + "abc" + EOM + "<|start|>assistant to=user" + MSG + "xyz" + EOT
        whole = self.feed(text, chunks=1)
        streamed = self.feed(text, chunks=40)
        self.assertEqual([(k, t) for k, t, _ in whole], [("reasoning", "abc"), ("content", "xyz")])
        # streamed pieces of one channel may come as several events: concatenated they are the whole run's
        runs = []
        for kind, t, _ in streamed:
            if runs and runs[-1][0] == kind:
                runs[-1][1] += t
            else:
                runs.append([kind, t])
        self.assertEqual([(k, t) for k, t in runs], [("reasoning", "abc"), ("content", "xyz")])

    def test_answer_only(self):
        text = " to=user" + MSG + "Hi there" + EOT
        self.assertEqual(self.feed(text), [("content", "Hi there", None)])

    def test_tool_call_channel(self):
        text = (" to=self" + MSG + "call a tool" + EOM + "<|start|>assistant to=get_time" + MSG +
                "<atem:function_calls>\n<atem:invoke name=\"get_time\">\n"
                "<atem:parameter name=\"tz\">Europe/Berlin</atem:parameter>\n"
                "<atem:parameter name=\"utc_offset\">2</atem:parameter>\n"
                "<atem:parameter name=\"opts\">{\"a\": [1, 2]}</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls>" + EOT)
        evs = self.feed(text)
        self.assertEqual(evs[0], ("reasoning", "call a tool", None))
        self.assertEqual(evs[1][0], "tool_start")
        self.assertEqual(evs[1][2][0], "get_time")
        self.assertEqual(evs[2][0], "tool_call")
        self.assertEqual(evs[2][2], ("get_time", {"tz": "Europe/Berlin", "utc_offset": 2, "opts": {"a": [1, 2]}}))

    def test_commentary_channel_is_content(self):
        text = (" to=commentary" + MSG + "one moment" + EOM + "<|start|>assistant to=user" + MSG + "done" + EOT)
        self.assertEqual(self.feed(text), [("content", "one moment", None), ("content", "done", None)])

    def test_plain_text_without_a_channel_header_is_content(self):
        self.assertEqual(self.feed("just text" + EOT), [("content", "just text", None)])

    def test_a_call_cut_off_at_the_turn_end_is_kept(self):
        text = (" to=now" + MSG + "<atem:function_calls>\n<atem:invoke name=\"now\">\n"
                "<atem:parameter name=\"x\">1</atem:parameter>\n</atem:invoke>")
        evs = self.feed(text)
        self.assertEqual(evs[-1][0], "tool_call")
        self.assertEqual(evs[-1][2], ("now", {"x": 1}))

    def test_atem_arguments_value_types(self):
        block = ("<atem:function_calls>\n<atem:invoke name=\"f\">\n"
                 "<atem:parameter name=\"s\">text value</atem:parameter>\n"
                 "<atem:parameter name=\"b\">true</atem:parameter>\n"
                 "<atem:parameter name=\"n\">-3.5</atem:parameter>\n"
                 "<atem:parameter name=\"l\">[1, 2]</atem:parameter>\n"
                 "</atem:invoke>\n</atem:function_calls>")
        self.assertEqual(atem_arguments(block), {"s": "text value", "b": True, "n": -3.5, "l": [1, 2]})


if __name__ == "__main__":
    unittest.main()
