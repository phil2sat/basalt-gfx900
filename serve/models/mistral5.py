"""The Mistral 5 Nano (`nemochonk`) dialect: the model's own Jinja template (tokenizer/chat_template.jinja in the
pack), `[THINK] ... [/THINK]` reasoning and `[TOOL_CALLS]NAME[ARGS]{json}` calls.

The template writes the release's Tekken tokens: `[SYSTEM_PROMPT]`, `[INST]`/`[/INST]`, `[MODEL_SETTINGS]` with the
reasoning effort (low, high or max), `[THINK]`/`[/THINK]`, `[AVAILABLE_TOOLS]`, `[TOOL_CALLS]`+`[ARGS]`,
`[TOOL_RESULTS]`, `[IMG]` for a picture's rows, and ends a reply with the end-of-text token (`</s>`).
"""
from __future__ import annotations

import json

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

THINK_OPEN, THINK_CLOSE = "[THINK]", "[/THINK]"
CALLS, ARGS = "[TOOL_CALLS]", "[ARGS]"
EFFORT_LEVELS = {"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}


class Mistral5Parser:
    """Incremental parser: `[THINK]` reasoning (the model writes the token itself), the answer, and calls written as
    `[TOOL_CALLS]NAME[ARGS]{json arguments}` — the arguments one JSON object, streamed while it arrives."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "reasoning" if thinking else "content"
        self.started = False
        self.buf = ""
        self.stream_tools = stream_tools
        self.tools = tools or []
        self.name = ""
        self.call: ToolCall | None = None
        self.args_text = ""
        self.depth = 0
        self.in_str = False
        self.esc = False
        self.streamed = 0

    # ------------------------------------------------------------------ helpers
    def _args_stream(self, out: list) -> None:
        if self.stream_tools and self.streamed < len(self.args_text):
            out.append(Event("tool_args", self.args_text[self.streamed:], call=self.call))
            self.streamed = len(self.args_text)

    def _close_call(self, out: list) -> None:
        raw = self.args_text.strip() or "{}"
        try:
            args = json.loads(raw)
            if not isinstance(args, dict):
                args = {}
        except ValueError:
            args = {}
        self._args_stream(out)
        out.append(Event("tool_call", call=ToolCall(name=self.name, arguments=args, id=self.call.id if self.call else None)))
        self.call, self.args_text, self.depth, self.in_str, self.esc, self.streamed = None, "", 0, False, False, 0
        self.state = "content"

    # ------------------------------------------------------------------ the states
    def _advance(self, out: list) -> bool:
        """One step; True when the buffer may still hold more to parse."""
        if not self.started:
            # the template has no generation prompt: the model writes its thinking block's opening itself, and the
            # tag is not part of the reasoning (a reply that opens with something else keeps the state it was given)
            if THINK_OPEN.startswith(self.buf):
                if self.buf != THINK_OPEN:
                    return False
                self.buf = ""
                self.state = "reasoning"
            elif self.buf.startswith(THINK_OPEN):
                self.buf = self.buf[len(THINK_OPEN):]
                self.state = "reasoning"
            self.started = True
        if self.state == "reasoning":
            i = self.buf.find(THINK_CLOSE)
            if i >= 0:
                if i:
                    out.append(Event("reasoning", self.buf[:i]))
                self.buf, self.state = self.buf[i + len(THINK_CLOSE):], "content"
                return True
            keep = frontend.hold_back(self.buf, (THINK_CLOSE,))
            if len(self.buf) > keep:
                out.append(Event("reasoning", self.buf[:len(self.buf) - keep]))
                self.buf = self.buf[len(self.buf) - keep:]
            return False
        if self.state == "content":
            i = self.buf.find(CALLS)
            if i >= 0:
                if i:
                    out.append(Event("content", self.buf[:i]))
                self.buf, self.state = self.buf[i + len(CALLS):], "name"
                return True
            keep = frontend.hold_back(self.buf, (CALLS,))
            if len(self.buf) > keep:
                out.append(Event("content", self.buf[:len(self.buf) - keep]))
                self.buf = self.buf[len(self.buf) - keep:]
            return False
        if self.state == "name":
            j = self.buf.find(ARGS)
            if j < 0:
                return False                    # the name (and [ARGS]) still arriving
            self.name = self.buf[:j].strip()
            self.buf, self.state = self.buf[j + len(ARGS):], "args"
            self.args_text, self.depth, self.in_str, self.esc, self.streamed = "", 0, False, False, 0
            self.call = ToolCall(name=self.name, arguments={})
            if self.stream_tools:
                out.append(Event("tool_start", call=self.call))
            return True
        # state == "args": one JSON object
        if not self.args_text and self.depth == 0:
            s = self.buf.lstrip()
            if not s:
                return False
            if not s.startswith("{"):
                # not a JSON object: the call is dropped and the text is the answer's
                self.call, self.state, self.buf = None, "content", s
                return True
            self.buf = s
        take = self.buf
        self.buf = ""
        for k, ch in enumerate(take):
            self.args_text += ch
            if self.in_str:
                if self.esc:
                    self.esc = False
                elif ch == "\\":
                    self.esc = True
                elif ch == '"':
                    self.in_str = False
                continue
            if ch == '"':
                self.in_str = True
            elif ch == "{":
                self.depth += 1
            elif ch == "}":
                self.depth -= 1
                if self.depth == 0:
                    self._args_stream(out)
                    rest = take[k + 1:]
                    self.buf = rest
                    self._close_call(out)
                    return bool(rest)
        self._args_stream(out)
        return False

    def _run(self, final: bool) -> list[Event]:
        out: list[Event] = []
        while self._advance(out):
            pass
        if final:
            if self.state == "args" and self.depth > 0:      # a truncated object: no call
                self.call, self.state, self.args_text = None, "content", ""
            if self.buf:
                ev = "reasoning" if self.state == "reasoning" else "content"
                out.append(Event(ev, self.buf))
                self.buf = ""
        return out

    # ------------------------------------------------------------------ the parser interface
    def feed(self, text: str) -> list[Event]:
        self.buf += text
        return self._run(False)

    def finish(self) -> list[Event]:
        return self._run(True)


class Mistral5(Dialect):
    name = "mistral5"
    stop_texts = ("</s>",)
    think_open = THINK_OPEN
    reasoning_close = THINK_CLOSE
    image_pad = "[IMG]"
    # chat_template.jinja: tools, several calls per turn, reasoning effort low/high/max, a system turn
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": False}

    def effort_level(self, level):
        """The frontend's level as the template takes it: only low, high and max exist (medium and xhigh map up)."""
        return EFFORT_LEVELS.get(level, level)

    def template(self, source):
        return frontend.ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return Mistral5Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def video_text(self, times, rows):
        raise NotImplementedError("mistral5 reads no video")

    def forced_opening(self, name):
        return CALLS + (name or "") + ARGS + "{"
