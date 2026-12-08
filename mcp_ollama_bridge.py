#!/usr/bin/env python3
"""
Servidor MCP (stdio, 100% Python stdlib) para conectar Ollama local (127.0.0.1:11434)
directamente con el chat de Antigravity.
"""

import json
import os
import sys
import urllib.error
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "mimo-v2.6:9b")


def ollama_request(path: str, payload: dict | None = None, timeout: int = 120) -> dict:
    url = f"{OLLAMA_URL.rstrip('/')}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


TOOLS = [
    {
        "name": "ollama_listar_modelos",
        "description": "Lista los modelos instalados en Ollama local (127.0.0.1:11434).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "ollama_consultar",
        "description": "Envía un prompt al agente local Ollama en tu GPU y devuelve su respuesta.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Pregunta o instrucción para Ollama"},
                "modelo": {"type": "string", "description": "Ej: llama3.1:8b, mimo-v2.6:9b, qwen2.5:1.5b"},
                "sistema": {"type": "string", "description": "Instrucción de sistema opcional"},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ollama_analizar_archivo",
        "description": "Lee un archivo local y le pide a Ollama que lo analice o resuma.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ruta": {"type": "string", "description": "Ruta absoluta al archivo"},
                "pregunta": {"type": "string", "description": "Qué analizar del archivo"},
                "modelo": {"type": "string", "description": "Modelo Ollama a usar"},
            },
            "required": ["ruta", "pregunta"],
            "additionalProperties": False,
        },
    },
]


def handle_tool_call(name: str, args: dict) -> dict:
    try:
        if name == "ollama_listar_modelos":
            res = ollama_request("/api/tags")
            modelos = [m.get("name") for m in res.get("models", [])]
            return {"content": [{"type": "text", "text": json.dumps({"modelos": modelos}, ensure_ascii=False)}]}

        if name == "ollama_consultar":
            modelo = args.get("modelo") or DEFAULT_MODEL
            msgs = []
            if args.get("sistema"):
                msgs.append({"role": "system", "content": args["sistema"]})
            msgs.append({"role": "user", "content": args["prompt"]})
            res = ollama_request("/api/chat", {"model": modelo, "messages": msgs, "stream": False})
            texto = (res.get("message") or {}).get("content", "")
            return {"content": [{"type": "text", "text": texto}]}

        if name == "ollama_analizar_archivo":
            ruta = args["ruta"]
            with open(ruta, "r", encoding="utf-8", errors="replace") as f:
                contenido = f.read(24000)
            modelo = args.get("modelo") or DEFAULT_MODEL
            prompt = f"Archivo: {ruta}\nPregunta: {args['pregunta']}\n\nContenido:\n```\n{contenido}\n```"
            res = ollama_request(
                "/api/chat",
                {"model": modelo, "messages": [{"role": "user", "content": prompt}], "stream": False},
            )
            texto = (res.get("message") or {}).get("content", "")
            return {"content": [{"type": "text", "text": texto}]}

        return {"isError": True, "content": [{"type": "text", "text": f"Herramienta desconocida: {name}"}]}
    except Exception as exc:
        return {"isError": True, "content": [{"type": "text", "text": f"Error Ollama: {exc}"}]}


def send_response(req_id, result=None, error=None) -> None:
    msg = {"jsonrpc": "2.0", "id": req_id}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue

        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}

        if method == "initialize":
            send_response(
                req_id,
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "ollama-local", "version": "1.0.0"},
                },
            )
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            send_response(req_id, {"tools": TOOLS})
        elif method == "tools/call":
            res = handle_tool_call(params.get("name", ""), params.get("arguments") or {})
            send_response(req_id, res)
        elif req_id is not None:
            send_response(req_id, error={"code": -32601, "message": f"Método no soportado: {method}"})


if __name__ == "__main__":
    main()
