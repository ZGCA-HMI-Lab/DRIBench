"""Single-worker localhost backend for the Qwen3.5 Fast-RUA SFT checkpoint."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import re
import traceback
import uuid

from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


def parse_reply(text):
    calls = []
    for name, body in re.findall(r"<function=(python|finish)>(.*?)</function>", text, re.S):
        args = {key: value.strip("\n") for key, value in
                re.findall(r"<parameter=(\w+)>(.*?)</parameter>", body, re.S)}
        calls.append(dict(id=uuid.uuid4().hex, type="function",
                          function=dict(name=name, arguments=json.dumps(args))))
    content = text.split("<tool_call>")[0] if calls else text
    return dict(message=dict(role="assistant", content=content, tool_calls=calls),
                finish_reason="tool_calls" if calls else "stop")


@torch.inference_mode()
def infer(body):
    messages = body["messages"]
    for message in messages:
        for call in message.get("tool_calls", []):
            fn = call["function"]
            fn["arguments"] = json.loads(fn["arguments"])
        if isinstance(message.get("content"), list):
            for part in message["content"]:
                if part["type"] == "image_url":
                    uri = part.pop("image_url")["url"]
                    image = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
                    part.update(type="image", image=image.convert("RGB"))
    inputs = processor.apply_chat_template(
        messages, tools=body["tools"], add_generation_prompt=True, enable_thinking=False,
        tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
    out = model.generate(**inputs, max_new_tokens=body.get("max_tokens", 1024), do_sample=False)
    text = processor.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print(text, flush=True)
    count = inputs.input_ids.shape[1]
    return {"choices": [parse_reply(text)],
            "usage": {"prompt_tokens": count, "completion_tokens": out.shape[1] - count}}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        try:
            reply = json.dumps(infer(json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
        except Exception:
            traceback.print_exc()
            return self.send_error(400, "Inference failed, see local model log")
        finally:
            if getattr(args, "release_cache", False):
                torch.cuda.empty_cache()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(reply.encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="policy/FastRUA/pretrained_model")
    parser.add_argument("--port", type=int, default=48710)
    args = parser.parse_args()
    args.release_cache = args.path.rstrip('/').lower().endswith('fast-rua-27b-rl')
    processor = AutoProcessor.from_pretrained(args.path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.path, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda"},
        attn_implementation="sdpa").eval()
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        print("Ready", args.port, flush=True)
        server.serve_forever()
