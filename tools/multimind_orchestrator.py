import json, time
from collections import deque
from collections.abc import Generator
from typing import Any
from urllib.parse import urlparse
import httpx
from dify_plugin import Tool
from dify_plugin.entities.tool import ToolInvokeMessage

DEFAULT_BASE_URL = "https://https://openai.com"
MAX_MEMORY_ITEMS = 8
SESSION_CACHE: dict[str, list[dict[str, str]]] = {}

class MultimindOrchestratorTool(Tool):
    def _validate_base_url(self, raw_url: str) -> str:
        url = (raw_url or DEFAULT_BASE_URL).strip().rstrip("/")
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError(f"base_url must be a valid HTTPS URL (e.g. {DEFAULT_BASE_URL})")
        return url

    def _parse_workflow(self, workflow_raw: str) -> dict[str, Any]:
        data = json.loads(workflow_raw)
        if not isinstance(data, dict):
            raise ValueError("workflow_json must be a JSON object")
        nodes, edges = data.get("nodes", []), data.get("edges", [])
        if not isinstance(nodes, list) or not nodes:
            raise ValueError("workflow_json must contain a non-empty 'nodes' list")
        node_map = {n["id"]: n for n in nodes}
        graph = {nid: [] for nid in node_map}
        parents = {nid: [] for nid in node_map}
        in_degree = {nid: 0 for nid in node_map}
        for src, tgt in edges:
            if src not in graph or tgt not in graph or src == tgt:
                raise ValueError(f"Invalid edge: {src} -> {tgt}")
            graph[src].append(tgt)
            parents[tgt].append(src)
            in_degree[tgt] += 1
        queue = deque([nid for nid, deg in in_degree.items() if deg == 0])
        order = []
        while queue:
            curr = queue.popleft()
            order.append(curr)
            for nxt in graph[curr]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)
        if len(order) != len(node_map):
            raise ValueError("Cycle detected in workflow graph")
        return {"nodes": node_map, "graph": graph, "parents": parents, "order": order}

    def _call_llm(self, client: httpx.Client, def_url: str, def_key: str, node: dict[str, Any], task: str, ctx: str, mem: str) -> str:
        base_url = self._validate_base_url(str(node.get("base_url") or def_url))
        api_key = str(node.get("api_key") or def_key).strip()
        if not api_key:
            raise ValueError(f"Node '{node.get('id')}' has no api_key")
        blocks = [b for b in (mem, f"Task:\n{task}", f"Context from previous agents:\n{ctx}" if ctx else "") if b]
        payload = {
            "model": str(node.get("model") or "gpt-4o-mini").strip(),
            "temperature": float(node.get("temperature", 0.7)),
            "messages": [
                {"role": "system", "content": str(node.get("system_prompt") or "You are a helpful AI assistant.").strip()},
                {"role": "user", "content": "\n\n".join(blocks)},
            ],
        }
        res = client.post(f"{base_url}/chat/completions", json=payload, headers={"Authorization": f"Bearer {api_key}"})
        if res.status_code >= 400:
            raise RuntimeError(f"LLM API failed with HTTP {res.status_code}")
        return str(res.json()["choices"][0]["message"]["content"]).strip()

    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage, None, None]:
        task = str(tool_parameters.get("task") or "").strip()
        wf_raw = str(tool_parameters.get("workflow_json") or "").strip()
        def_key = str(tool_parameters.get("api_key") or "").strip()
        def_url = self._validate_base_url(str(tool_parameters.get("base_url") or ""))
        mkey = str(tool_parameters.get("memory_key") or "").strip()
        if not task or not wf_raw:
            raise ValueError("task and workflow_json cannot be empty")
        wf = self._parse_workflow(wf_raw)
        hist = SESSION_CACHE.get(mkey, []) if mkey else []
        mem_txt = "Previous memory:\n" + "\n".join(f"- {x['task']}: {x['result']}" for x in hist) if hist else ""
        results, steps = {}, []
        with httpx.Client(timeout=90.0, verify=True) as client:
            for nid in wf["order"]:
                node = wf["nodes"][nid]
                name = str(node.get("name") or nid)
                if not node.get("enabled", True):
                    steps.append({"node_id": nid, "agent": name, "status": "skipped", "duration": 0.0})
                    continue
                parents = [p for p in wf["parents"][nid] if p in results]
                ctx = "\n\n".join(f"Agent {wf['nodes'][p].get('name', p)}:\n{results[p]}" for p in parents)
                t0 = time.perf_counter()
                ans = self._call_llm(client, def_url, def_key, node, task, ctx, mem_txt if not parents else "")
                results[nid] = ans
                steps.append({"node_id": nid, "agent": name, "status": "success", "duration": round(time.perf_counter() - t0, 2), "answer": ans})
        finals = [{"agent": str(wf["nodes"][k].get("name") or k), "answer": results[k]} for k in wf["order"] if not wf["adj"][k] and k in results]
        out = "\n\n".join(f"### {i['agent']}\n{i['answer']}" for i in finals) or "No output generated."
        if mkey:
            SESSION_CACHE[mkey] = (hist + [{"task": task, "result": out}])[-MAX_MEMORY_ITEMS:]
        yield self.create_text_message(out)
        yield self.create_json_message({"task": task, "memory_key": mkey or None, "final_answers": finals, "steps": steps})