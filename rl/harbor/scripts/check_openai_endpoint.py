#!/usr/bin/env python3
"""Long-context correctness check for an OpenAI-compatible chat endpoint.

Sends needle-in-a-haystack lookups at several prompt lengths, one at a time,
then the same kind of lookups as one concurrent batch. Each prompt lists
numbered lines with values and asks for the value on one line; the expected
answer is known, so a wrong answer, a reply made of "!" (token id 0, which
some TPU serving bugs emit when logits are NaN), or an HTTP error fails the
check. Uses only the Python standard library.

Example:
  python3 check_openai_endpoint.py --base_url http://localhost:8000/v1 \
      --model qwen --lengths 4000,32000,64000,120000 --concurrency 16
"""

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.error
import urllib.request

# Each haystack line is 20-24 tokens for Qwen-family tokenizers (more for
# longer haystacks, whose line numbers have more digits); using the upper end
# keeps prompts at or below the target. The real count is read back from the
# server's `usage.prompt_tokens`.
_TOKENS_PER_LINE = 24


def build_prompt(target_tokens: int, seed: int) -> tuple[str, str]:
  """Returns (prompt, expected_answer) for a prompt of ~target_tokens."""
  n = max(20, target_tokens // _TOKENS_PER_LINE)
  lines = [
      f"Line {i}: item {seed}-{i} records value {(i * 7 + seed * 13) % 1009}."
      for i in range(n)
  ]
  # Put the needle at a seed-dependent depth (10%..90% of the haystack).
  target = int(n * (0.1 + 0.8 * ((seed * 37) % 100) / 100))
  question = (
      f"\n\nWhat value is recorded on Line {target}? Answer with the number"
      " only."
  )
  return "\n".join(lines) + question, str((target * 7 + seed * 13) % 1009)


def ask(args, target_tokens: int, seed: int) -> dict:
  prompt, expected = build_prompt(target_tokens, seed)
  body = {
      "model": args.model,
      "messages": [{"role": "user", "content": prompt}],
      "temperature": 0.0,
      "max_tokens": args.max_tokens,
  }
  headers = {"Content-Type": "application/json"}
  if args.api_key:
    headers["Authorization"] = f"Bearer {args.api_key}"
  req = urllib.request.Request(
      args.base_url.rstrip("/") + "/chat/completions",
      data=json.dumps(body).encode(),
      headers=headers,
  )
  start = time.time()
  result = {"target_tokens": target_tokens, "seed": seed, "expected": expected}
  try:
    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
      reply = json.load(resp)
  except (urllib.error.URLError, TimeoutError, OSError) as e:
    detail = ""
    if isinstance(e, urllib.error.HTTPError):
      detail = e.read().decode(errors="replace")[:300]
    result.update(ok=False, error=f"{e} {detail}".strip())
    return result
  content = (reply["choices"][0]["message"].get("content") or "").strip()
  result.update(
      prompt_tokens=reply.get("usage", {}).get("prompt_tokens"),
      answer=content[:60],
      seconds=round(time.time() - start, 1),
  )
  if "!!" in content:
    result.update(ok=False, error="reply contains '!!' (token-0/NaN symptom)")
  elif content.rstrip(".") != expected:
    result.update(ok=False, error="wrong answer")
  else:
    result["ok"] = True
  return result


def main(argv=None) -> int:
  p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  p.add_argument("--base_url", default="http://localhost:8000/v1")
  p.add_argument("--model", default="qwen")
  p.add_argument(
      "--api_key",
      default=None,
      help="Bearer token (defaults to $OPENAI_API_KEY if set).",
  )
  p.add_argument(
      "--lengths",
      default="4000,16000,32000,64000",
      help="Comma-separated target prompt lengths in tokens (sequential).",
  )
  p.add_argument(
      "--concurrency",
      type=int,
      default=16,
      help="Size of the concurrent batch (0 skips it).",
  )
  p.add_argument(
      "--concurrent_max_tokens",
      type=int,
      default=0,
      help=(
          "Longest prompt in the concurrent batch (default: max of --lengths)."
      ),
  )
  p.add_argument("--max_tokens", type=int, default=16)
  p.add_argument("--timeout", type=float, default=1800)
  args = p.parse_args(argv)
  if args.api_key is None:
    args.api_key = os.environ.get("OPENAI_API_KEY", "")

  lengths = [int(x) for x in args.lengths.split(",") if x]
  results = []
  print(f"sequential lookups at {lengths}", flush=True)
  for i, n in enumerate(lengths):
    r = ask(args, n, seed=i + 1)
    print(json.dumps(r), flush=True)
    results.append(r)

  if args.concurrency > 0:
    top = args.concurrent_max_tokens or max(lengths)
    sizes = [
        max(1000, top * (k + 1) // args.concurrency)
        for k in range(args.concurrency)
    ]
    print(f"concurrent batch of {len(sizes)} up to {top} tokens", flush=True)
    with concurrent.futures.ThreadPoolExecutor(len(sizes)) as ex:
      batch = list(
          ex.map(
              lambda kv: ask(args, kv[1], seed=100 + kv[0]), enumerate(sizes)
          )
      )
    for r in batch:
      print(json.dumps(r), flush=True)
    results += batch

  bad = [r for r in results if not r["ok"]]
  print(
      f"SUMMARY: {len(results) - len(bad)}/{len(results)} correct,"
      f" {len(bad)} failed",
      flush=True,
  )
  return 1 if bad else 0


if __name__ == "__main__":
  sys.exit(main())
