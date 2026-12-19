"""An assistant prefill: a request whose last message is an assistant message continues it (llama.cpp's
prefill_assistant / continue_final_message) instead of closing the turn and opening a second one."""
from __future__ import annotations

import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.models.qwen import Qwen
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "serve/chat_template.jinja"
THINK_OPEN = "<|im_start|>assistant\n<think>\n"


def service():
    tok = ByteTokenizer()
    return Service(MockEngine(tok, "</think>ok", max_context=4096), tok, ChatTemplate.from_file(TEMPLATE),
                   model_name="qwen", dialect=Qwen())


def render(msgs, **kwargs):
    svc = service()
    kw = {"enable_thinking": True}
    kw.update(kwargs.pop("kw", {}))
    return svc.render_text(msgs, None, kw, **kwargs)[0]


class PrefillContinue(unittest.TestCase):
    def test_prefill_continues_inside_thinking(self):
        p = render([{"role": "user", "content": "start"},
                    {"role": "assistant", "content": "<think>\nDenk Prozess:\n\n1. "}])
        self.assertTrue(p.endswith(THINK_OPEN + "Denk Prozess:\n\n1. "), p[-80:])
        self.assertNotIn("<think><think>", p)

    def test_prefill_with_thinking_off_continues_the_answer(self):
        p = render([{"role": "user", "content": "x"},
                    {"role": "assistant", "content": "The capital of France is"}], kw={"enable_thinking": False})
        self.assertTrue(p.endswith("The capital of France is"), p[-80:])
        self.assertNotIn("<|im_end|>", p[p.rindex("<|im_start|>assistant"):])

    def test_reasoning_content_prefill(self):
        p = render([{"role": "user", "content": "start"},
                    {"role": "assistant", "content": "", "reasoning_content": "Denk Prozess:\n\n1. "}])
        self.assertTrue(p.endswith(THINK_OPEN + "Denk Prozess:\n\n1. "), p[-80:])

    def test_a_user_turn_gets_the_generation_prompt(self):
        p = render([{"role": "user", "content": "What is the capital of France?"}])
        self.assertTrue(p.endswith(THINK_OPEN), p[-40:])

    def test_no_continuation_when_asked(self):
        # a forced tool call opens a new reply: continue_final=False renders the turn closed
        p = render([{"role": "user", "content": "start"},
                    {"role": "assistant", "content": "partial"}], continue_final=False)
        self.assertTrue(p.endswith(THINK_OPEN), p[-40:])

    def test_tool_calls_are_not_continued(self):
        p = render([{"role": "user", "content": "start"},
                    {"role": "assistant", "content": "let me look",
                     "tool_calls": [{"id": "1", "type": "function",
                                     "function": {"name": "f", "arguments": {}}}]}])
        self.assertTrue(p.endswith(THINK_OPEN), p[-40:])


    def test_prefill_lead_is_the_start_of_the_reply(self):
        """The continued text is the reply's beginning (llama.cpp returns it so): a client's "start reply with" is
        an answer that starts with it, not only a prompt that does."""
        svc = service()
        msgs = [{"role": "user", "content": "start"},
                {"role": "assistant", "content": "<think>\nDenk Prozess: \n\n  1. "}]
        lead = svc.prefill_lead(msgs, None, {"enable_thinking": True})
        self.assertEqual(lead, ("Denk Prozess: \n\n  1. ", "reasoning"))
        ids = svc.tok.encode(svc.render_text(msgs, None, {"enable_thinking": True})[0], parse_special=True)
        events = list(svc.run(ids, True, None, 64, {}, threading.Event(), prefill=lead))
        first = next(x for k, x in events if k == "event" and x.kind == "reasoning")
        self.assertTrue(first.text.startswith("Denk Prozess: \n\n  1. "), first.text)

    def test_prefill_lead_with_thinking_off_is_content(self):
        svc = service()
        msgs = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "Antwort: "}]
        self.assertEqual(svc.prefill_lead(msgs, None, {"enable_thinking": False}), ("Antwort: ", "content"))


if __name__ == "__main__":
    unittest.main()
