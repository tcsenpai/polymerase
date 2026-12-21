#!/usr/bin/env python3
"""Turn traces/workloads/*.json (prompt + model response) into token ids for the host harness q4m_run.
Needs the `tokenizers` package (any python3 that has it).
Output: traces/prompt_ids.json  {key: {"ids": [...]}}   and  traces/workloads_meta.json {key: {"n_prompt", "n_resp"}}
Rendering is plain ChatML (<|im_start|>role\n...<|im_end|>\n ... assistant\n + response). It differs slightly from the model's
own chat template (no thinking markers beyond what the response text holds); good enough for routing statistics (caveat in docs).
"""
import glob, json, os
from tokenizers import Tokenizer

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK = os.path.expanduser("~/.config/flm/models/Qwen4-35B-A3B-lowmem-NPU2/tokenizer.json")


def main():
    tok = Tokenizer.from_file(TOK)
    ids_out, meta = {}, {}
    for p in sorted(glob.glob(os.path.join(LAB, "traces/workloads/*.json"))):
        w = json.load(open(p))
        prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in w["messages"]) + "<|im_start|>assistant\n"
        pi = tok.encode(prompt, add_special_tokens=False).ids
        ri = tok.encode(w["response"], add_special_tokens=False).ids
        ids_out[w["name"]] = {"ids": pi + ri}
        meta[w["name"]] = {"n_prompt": len(pi), "n_resp": len(ri)}
        print(w["name"], "prompt", len(pi), "response", len(ri))
    json.dump(ids_out, open(os.path.join(LAB, "traces/prompt_ids.json"), "w"))
    json.dump(meta, open(os.path.join(LAB, "traces/workloads_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
