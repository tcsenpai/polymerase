#!/usr/bin/env python3
"""Generate five neutral workloads against a running FastFlowLM server (OpenAI API) and save prompt + model response.
Public replacement for the private generator. Same output layout, so scripts/make_ids.py and the check scripts work unchanged.
Usage: gen_workloads_public.py [--base http://127.0.0.1:52700] [--model qwen4-lowmem:35b-a3b] [--max-tokens 700]
Output: traces/workloads/<name>.json  {name, messages, effort, response, usage, seconds}
Keys: chat_it (English chat; the key name is kept because the scripts refer to it), code_edit, tool_json, reasoning, longctx_qa.
The numbers published in the README were measured with different private prompts, so yours will differ slightly.
Stdlib only.
"""
import argparse, json, os, time, urllib.request

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CODE = """#include <list>
#include <string>
#include <unordered_map>

class LruCache {
public:
    explicit LruCache(size_t cap) : cap_(cap) {}
    bool get(const std::string& key, std::string& out) {
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        items_.splice(items_.begin(), items_, it->second);
        out = it->second->second;
        return true;
    }
    void put(const std::string& key, const std::string& value) {
        auto it = map_.find(key);
        if (it != map_.end()) {
            it->second->second = value;
            return;
        }
        items_.emplace_front(key, value);
        map_[key] = items_.begin();
        if (items_.size() > cap_) {
            auto last = items_.end();
            --last;
            items_.pop_back();
            map_.erase(last->first);
        }
    }
    size_t size() const { return items_.size(); }
private:
    size_t cap_;
    std::list<std::pair<std::string, std::string>> items_;
    std::unordered_map<std::string, std::list<std::pair<std::string, std::string>>::iterator> map_;
};
"""


def long_document(n_sections=34):
    """Deterministic synthetic handbook (about 5k tokens) so the long-context prompt needs no outside files."""
    sites = ["Alder Ridge", "Birch Hollow", "Cedar Flats", "Dune Point", "Elm Crossing", "Fern Basin", "Gorse Hill", "Heron Bay"]
    out = ["# Field Sensor Network Handbook (synthetic test document)", ""]
    for i in range(n_sections):
        s = sites[i % len(sites)]
        n = i + 1
        out.append(f"## Section {n}: station {s}-{n:02d}")
        out.append(f"Station {s}-{n:02d} was installed at an elevation of {120 + 37 * n} m and reports every {5 + (n * 3) % 20} minutes. "
                   f"Its battery lasts {40 + (n * 7) % 50} days without sun, and the radio link uses channel {1 + (n * 5) % 11}. "
                   f"During the winter calibration the temperature probe drifted by {0.05 + (n % 7) * 0.03:.2f} degrees and was replaced in week {2 + (n * 3) % 50}. ")
        out.append(f"The cold-start procedure takes {30 + (n * 11) % 90} seconds when the cache is empty and {4 + n % 6} seconds when the last known "
                   f"configuration is still stored. Packet loss above {1 + n % 5} percent triggers a switch to the backup gateway, which adds "
                   f"{20 + (n * 13) % 80} ms of latency. Maintenance visits are scheduled every {3 + n % 9} months.")
        out.append("")
    out.append("## Appendix: limits")
    out.append("The slowest part of the network is the gateway uplink, which is limited by the shared radio channel, not by the stations. "
               "A cold start is always slower than a warm start because the configuration must be fetched again over the uplink. "
               "Stations at higher elevation have longer battery life in winter but worse radio links.")
    return "\n".join(out)


def workloads():
    tools = json.dumps([
        {"name": "search_files", "args": {"pattern": "str", "path": "str"}},
        {"name": "read_file", "args": {"path": "str", "offset": "int", "limit": "int"}},
        {"name": "run_shell", "args": {"command": "str"}},
        {"name": "write_file", "args": {"path": "str", "content": "str"}},
    ])
    return [
        dict(name="chat_it", effort="none", messages=[
            {"role": "user", "content": "Hi! I am planning a two-day weekend trip to a coastal town with a friend. Rain is forecast for Saturday. "
             "Give me a detailed plan for both days, with what to eat, realistic timings and two indoor alternatives. "
             "Answer in a conversational tone."}]),
        dict(name="code_edit", effort="none", messages=[
            {"role": "user", "content": "Here is a C++ class. Find two real bugs or risks, explain each, then rewrite the most "
             "important function with a fix and add a small unit test (plain asserts).\n\n```cpp\n" + CODE + "\n```"}]),
        dict(name="tool_json", effort="none", messages=[
            {"role": "system", "content": "You are a coding agent. Available tools (JSON schema summary): " + tools +
             "\nAlways answer with ONLY a JSON array of tool calls: [{\"tool\": name, \"args\": {...}}, ...]."},
            {"role": "user", "content": "Find where the cache decides to evict an entry, read the 40 lines around it, "
             "then write a summary to notes/evict.md and run the tests. Plan all the calls you need up front (at least 6)."}]),
        dict(name="longctx_qa", effort="none", messages=[
            {"role": "user", "content": long_document() + "\n\nUsing only the text above answer in detail: (1) what limits the speed of the "
             "network, (2) what happens on a cold start versus a warm start, with numbers from two stations, (3) how elevation affects "
             "battery life and radio quality."}]),
        dict(name="reasoning", effort="high", messages=[
            {"role": "user", "content": "Five houses in a row each have a different color, author nationality, drink, pet and hobby. "
             "The Norwegian lives in the first house. The green house is immediately right of the white house. The author of the green "
             "house drinks coffee. The person who plays chess keeps birds. The author of the yellow house paints. The man in the middle "
             "house drinks milk. The Dane drinks tea. The cyclist lives next to the one with cats. The painter lives next to the one "
             "with horses. The reader drinks beer. The German climbs. The Norwegian lives next to the blue house. Who owns the fish? "
             "Work it out step by step, then verify the solution against every clue."}]),
    ]


def call(base, model, w, max_tokens):
    body = {"model": model, "messages": w["messages"], "max_tokens": max_tokens, "temperature": 0, "stream": False,
            "reasoning_effort": w["effort"]}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=900))
    msg = d["choices"][0]["message"]
    rc = msg.get("reasoning_content") or ""
    text = ("<think>\n" + rc + "\n</think>\n\n" if rc else "") + (msg.get("content") or "")
    return text, d.get("usage", {}), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:52700")
    ap.add_argument("--model", default="qwen4-lowmem:35b-a3b")
    ap.add_argument("--max-tokens", type=int, default=700)
    a = ap.parse_args()
    out = os.path.join(LAB, "traces/workloads"); os.makedirs(out, exist_ok=True)
    for w in workloads():
        text, usage, secs = call(a.base, a.model, w, 1400 if w["name"] == "reasoning" else a.max_tokens)
        w.update(response=text, usage=usage, seconds=round(secs, 1))
        with open(os.path.join(out, w["name"] + ".json"), "w") as f:
            json.dump(w, f, ensure_ascii=False, indent=1)
        print(w["name"], usage.get("prompt_tokens"), "->", usage.get("completion_tokens"), "tok", w["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
