# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Copied from https://github.com/google/tunix (commit
# c4c5da1597bd6a7b3f2ce6ad9ba7e90a34a0c467),
# tunix/experimental/examples/deepswe_dist/deepswe.py. Changes:
#   - Kept the CodeAct reply parsers (lines 250-399) and their imports.

"""CodeActAgent reply parsers (OpenHands XML function calls)."""

from __future__ import annotations

import os
import re
from typing import Any

from harbor_env.harnesses.openhands_tunix import openhands_utils


def multi_tool_calls_enabled() -> bool:
  """Whether CodeActAgent runs every tool call of a turn, like OpenHands."""
  value = os.getenv("OPENHANDS_MULTI_TOOL_CALLS", "false")
  return value.strip().lower() in ("1", "true", "yes")


def parse_openhands_xml_action(action_str: str) -> Any:
  """Parses an XML function call while preserving multiline code indentation."""
  swe_action_cls = openhands_utils._get_swe_action_cls()  # pylint: disable=protected-access
  fn_match = re.search(r"<function\s*=\s*([^>]+)>", action_str)
  function_name = fn_match.group(1).strip() if fn_match else ""

  pattern = r"<parameter\s*=\s*([^>]+)>(.*?)</parameter>"
  param_matches = re.findall(pattern, action_str, flags=re.DOTALL)

  params: dict[str, str] = {}
  for param_key, param_value in param_matches:
    param_key = param_key.strip()
    if param_value.startswith("\r\n"):
      param_value = param_value[2:]
    elif param_value.startswith("\n"):
      param_value = param_value[1:]
    if param_value.endswith("\r\n"):
      param_value = param_value[:-2]
    elif param_value.endswith("\n"):
      param_value = param_value[:-1]
    params[param_key] = param_value

  return swe_action_cls(function_name, params)


def parse_codeact_response(response_text: str) -> tuple[str, Any]:
  """Parses a model response in CodeAct / OpenHands format."""
  swe_action_cls = openhands_utils._get_swe_action_cls()  # pylint: disable=protected-access
  xml_pattern = re.compile(
      r"(?s)(<function\s*=\s*([^>]+)>.*?(?:</function>|$))"
  )
  tc_pattern = re.compile(r"(?s)<tool_call>\s*(.*?)\s*(?:</tool_call>|$)")

  def _first_tool_call(text_slice: str) -> re.Match[str] | None:
    for m in tc_pattern.finditer(text_slice):
      if xml_pattern.search(m.group(1)):
        return m
    return None

  def _collect_candidates(text_slice: str, offset: int):
    found = []
    tc_match = _first_tool_call(text_slice)
    if tc_match:
      found.append((0, offset + tc_match.start(), "tool_call", tc_match))

    xml_match = xml_pattern.search(text_slice)
    if xml_match:
      if not tc_match or not (
          tc_match.start() <= xml_match.start() <= tc_match.end()
      ):
        found.append((0, offset + xml_match.start(), "xml", xml_match))
    return found

  think_end = response_text.rfind("</think>")
  if think_end != -1:
    post_think_offset = think_end + len("</think>")
    candidates = _collect_candidates(
        response_text[post_think_offset:], post_think_offset
    )
    if not candidates:
      candidates = _collect_candidates(response_text, 0)
  else:
    candidates = _collect_candidates(response_text, 0)

  if candidates:
    candidates.sort(key=lambda x: (x[0], x[1]))
    _, match_start, match_type, payload = candidates[0]

    if match_type == "xml":
      thought = response_text[:match_start].strip()
      xml_str = payload.group(1).strip()
      if not xml_str.endswith("</function>"):
        xml_str += "\n</function>"
      action = parse_openhands_xml_action(xml_str)
      return thought, action
    elif match_type == "tool_call":
      thought = response_text[:match_start].strip()
      inner_match = xml_pattern.search(payload.group(1).strip())
      assert inner_match is not None
      xml_str = inner_match.group(1).strip()
      if not xml_str.endswith("</function>"):
        xml_str += "\n</function>"
      action = parse_openhands_xml_action(xml_str)
      return thought, action

  if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in response_text:
    thought = response_text.replace(
        "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", ""
    ).strip()
    action = swe_action_cls("submit", {})
    return thought, action

  thought = response_text.strip()
  action = swe_action_cls("", {})
  return thought, action


def parse_codeact_response_all(response_text: str) -> tuple[str, list[Any]]:
  """Parses every tool call of a CodeAct / OpenHands response, in order."""
  thought, first = parse_codeact_response(response_text)
  _, think_sep, after_think = response_text.partition("</think>")
  content = after_think if think_sep else response_text
  function_pattern = re.compile(
      r"(?s)<function\s*=\s*[^>]+>.*?(?:</function>|$)"
  )
  opener_pattern = re.compile(r"<tool_call>|<function\s*=")
  calls = []
  pos = 0
  previous = None
  while (opener := opener_pattern.search(content, pos)) is not None:
    if opener.group(0) == "<tool_call>":
      start = opener.end()
      ends = [
          i
          for i in (
              content.find("</tool_call>", start),
              content.find("<tool_call>", start),
          )
          if i != -1
      ]
      end = min(ends) if ends else len(content)
      function = function_pattern.search(content[start:end])
      if function:
        calls.append(function.group(0))
      previous = "tool_call"
      pos = end + (
          len("</tool_call>") if content.startswith("</tool_call>", end) else 0
      )
    else:
      function = function_pattern.match(content, opener.start())
      if function is None:
        pos = opener.end()
        continue
      if previous != "bare":
        calls.append(function.group(0))
      previous = "bare"
      pos = function.end()
  actions = []
  for xml_str in calls:
    xml_str = xml_str.strip()
    if not xml_str.endswith("</function>"):
      xml_str += "\n</function>"
    actions.append(parse_openhands_xml_action(xml_str))
  return thought, actions or [first]
