"""The Muse Glimmer 1.5 (`muse-glimmer`) dialect: the model's own Jinja template (tokenizer/chat_template.jinja in the
pack), the ATEM channel reply and `<atem:function_calls>` tool calls.

The prompt ends with `<|start|>assistant`; a reply is a run of channels, each `<|start|>assistant to=RECIPIENT<|message|>`
(the first without its `<|start|>assistant`) followed by its text and ended by `<|eom|>` (more channels follow) or
`<|eot|>` (the turn ends):

  to=self        the private reasoning
  to=user        the answer to the user  (`to=commentary`: a visible interim message)
  to=TOOLNAME    a tool call, its text the ATEM block

    <atem:function_calls>
    <atem:invoke name="TOOLNAME">
    <atem:parameter name="PARAM">VALUE</atem:parameter>
    </atem:invoke>
    </atem:function_calls>

String and scalar parameter values are written as they are; lists and objects are JSON (the template's own rule), so a
value that parses as JSON is taken as that value and anything else as a string.
"""
from __future__ import annotations

import json
import re

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

EOM, EOT, MSG = "<|eom|>", "<|eot|>", "<|message|>"
BOS = "<|begin_of_text|>"
CHANNEL_TAGS = (EOM, EOT)
_INVOKE = re.compile(r"<atem:invoke\s+name=\"([^\"]*)\"\s*>(.*?)</atem:invoke>", re.S)
_PARAM = re.compile(r"<atem:parameter\s+name=\"([^\"]*)\"\s*>(.*?)</atem:parameter>", re.S)
# the template's effort levels and their budget numbers
EFFORT_LEVELS = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "xhigh"}


def _recipient_of(header: str) -> str:
    """The recipient a channel header names (`<|start|>assistant to=NAME`), "" when it names none."""
    i = header.find("to=")
    if i < 0:
        return ""
    return header[i + 3:].strip().split()[0] if header[i + 3:].strip() else ""


def _header_kind(text: str) -> str:
    """Whether `text` can be a channel header: "yes", "wait" (a prefix of one) or "no" (plain text)."""
    t = text.lstrip(" \n")
    if not t:
        return "wait"
    for p in ("<|start|>", "assistant", "to="):
        if t.startswith(p):
            return "yes"
        if p.startswith(t):
            return "wait"
    return "no"


def _value_of(raw: str):
    """A parameter's value: JSON for a list, an object, a number or a literal; the text itself otherwise."""
    s = raw.strip()
    if s.startswith("{") or s.startswith("[") or s in ("true", "false", "null"):
        try:
            return json.loads(s)
        except ValueError:
            return raw
    if s and (s[0].isdigit() or (s[0] == "-" and len(s) > 1 and s[1].isdigit())):
        try:
            return json.loads(s)
        except ValueError:
            return raw
    return raw


def atem_arguments(block: str) -> dict:
    """The arguments of an ATEM tool call block: the first invoke's parameters."""
    m = _INVOKE.search(block)
    body = m.group(2) if m else block
    return {k: _value_of(v) for k, v in _PARAM.findall(body)}


def atem_name(block: str, fallback: str) -> str:
    m = _INVOKE.search(block)
    return m.group(1) if m and m.group(1) else fallback


class MuseGlimmerParser:
    """Incremental ATEM channel parser: `to=self` reasoning, `to=user` content, `to=TOOL` an ATEM call."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "chan"
        self.buf = ""
        self.thinking = thinking
        self.tools = tools or []
        self.stream_tools = stream_tools
        self.recipient = ""
        self.call: ToolCall | None = None
        self.answered = False

    # ------------------------------------------------------------------ one step
    def _advance(self, out: list) -> bool:
        """One step; True when the buffer may still hold more to parse."""
        if self.state == "chan":
            if not self.buf:
                return False
            i = self.buf.find(MSG)
            if i >= 0:
                header = self.buf[:i]
                self.buf = self.buf[i + len(MSG):]
                self.recipient = _recipient_of(header)
                if self.recipient == "self":
                    self.state = "reasoning"
                elif self.recipient in ("", "user", "commentary", "analysis"):
                    self.state = "content"
                else:
                    self.state = "tool"
                    self.call = ToolCall(name=self.recipient, arguments={})
                    if self.stream_tools:
                        out.append(Event("tool_start", call=self.call))
                return True
            kind = _header_kind(self.buf)
            if kind == "yes":
                return False                       # the header is still arriving
            if kind == "wait":
                return False
            self.state = "content"                 # no header: the reply is plain content
            return True
        if self.state in ("reasoning", "content"):
            kind = "reasoning" if self.state == "reasoning" else "content"
            end, at = -1, -1
            for tag in CHANNEL_TAGS:
                k = self.buf.find(tag)
                if k >= 0 and (end < 0 or k < end):
                    end, at = k, len(tag)
            if end >= 0:
                if end:
                    out.append(Event(kind, self.buf[:end]))
                done = self.buf.startswith(EOT, end)
                self.buf = self.buf[end + at:]
                self.state = "end" if done else "chan"
                return bool(self.buf)
            keep = frontend.hold_back(self.buf, CHANNEL_TAGS)
            if len(self.buf) > keep:
                out.append(Event(kind, self.buf[:len(self.buf) - keep]))
                self.buf = self.buf[len(self.buf) - keep:]
            return False
        if self.state == "tool":
            end, at = -1, -1
            for tag in CHANNEL_TAGS:
                k = self.buf.find(tag)
                if k >= 0 and (end < 0 or k < end):
                    end, at = k, len(tag)
            if end < 0:
                return False
            block = self.buf[:end]
            done = self.buf.startswith(EOT, end)
            self.buf = self.buf[end + at:]
            self._finish_call(out, block)
            self.state = "end" if done else "chan"
            return bool(self.buf)
        return False

    def _finish_call(self, out: list, block: str) -> None:
        if self.call is None:
            self.call = ToolCall(name=atem_name(block, self.recipient or "tool"), arguments={})
        self.call.name = atem_name(block, self.call.name)
        self.call.arguments = atem_arguments(block)
        out.append(Event("tool_call", call=self.call))
        self.call = None

    def _run(self, final: bool) -> list:
        out: list = []
        while self._advance(out):
            pass
        if final:
            if self.state == "tool" and self.buf:
                self._finish_call(out, self.buf)     # the turn ended inside the block: what arrived is the call
            elif self.buf and self.state in ("reasoning", "content", "chan"):
                kind = "reasoning" if self.state == "reasoning" else "content"
                out.append(Event(kind, self.buf))
            self.buf = ""
            self.state = "end"
        return out

    # ------------------------------------------------------------------ the parser interface
    def feed(self, text: str) -> list:
        self.buf += text
        return self._run(False)

    def finish(self) -> list:
        return self._run(True)


class MuseGlimmer(Dialect):
    name = "museglimmer"
    stop_texts = (EOT, "<|end_of_text|>")
    # a thinking channel the server has to close itself opens the answer channel
    reasoning_close = EOM + "<|start|>assistant to=user<|message|>"
    image_pad = "<|patch|>"
    image_start = ""        # the template writes the pad alone (no <|vision_start|>): every <|patch|> is an image row
    # a call is its own message and ends the turn with <|eot|>: a named tool_choice's reply is that one call
    forced_call_ends_reply = True
    # chat_template.jinja: tools, one call per message, reasoning effort low/medium/high/xhigh, a system turn
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": False, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": False}

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return EFFORT_LEVELS.get(level, level)

    def template_kwargs(self, kwargs):
        out = dict(kwargs)
        if out.pop("enable_thinking", True) is False:
            out["reasoning_effort"] = "low"        # the template's lowest level: no thinking-off switch exists
        out.setdefault("bos_token", BOS)           # the template opens with `{{- bos_token -}}`
        return out

    def template(self, source):
        return frontend.ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return MuseGlimmerParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def video_text(self, times, rows):
        raise NotImplementedError("museglimmer reads no video")

    def forced_opening(self, name):
        who = name or "tool"
        return f" to={who}<|message|><atem:function_calls>\n<atem:invoke name=\"{who}\">\n"
