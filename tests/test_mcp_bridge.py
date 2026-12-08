import json
from unittest.mock import patch

import mcp_ollama_bridge as bridge


def test_tools_schema_has_required_tools():
    names = {t["name"] for t in bridge.TOOLS}
    assert {"ollama_listar_modelos", "ollama_consultar", "ollama_analizar_archivo"} == names


def test_handle_list_models():
    mock_resp = {"models": [{"name": "mimo-v2.6:9b"}, {"name": "qwen2.5-coder:7b"}]}
    with patch.object(bridge, "ollama_request", return_value=mock_resp) as mock_req:
        res = bridge.handle_tool_call("ollama_listar_modelos", {})
    mock_req.assert_called_once_with("/api/tags")
    payload = json.loads(res["content"][0]["text"])
    assert payload["modelos"] == ["mimo-v2.6:9b", "qwen2.5-coder:7b"]


def test_handle_consultar_with_system_prompt():
    mock_resp = {"message": {"content": "OK local"}}
    with patch.object(bridge, "ollama_request", return_value=mock_resp) as mock_req:
        res = bridge.handle_tool_call(
            "ollama_consultar",
            {"prompt": "Hola", "sistema": "Be concise", "modelo": "qwen2.5-coder:7b"},
        )
    assert res["content"][0]["text"] == "OK local"
    _, sent_payload = mock_req.call_args[0]
    assert sent_payload["model"] == "qwen2.5-coder:7b"
    assert sent_payload["messages"][0] == {"role": "system", "content": "Be concise"}
    assert sent_payload["messages"][1] == {"role": "user", "content": "Hola"}


def test_handle_analizar_archivo(tmp_path):
    sample = tmp_path / "sample.py"
    sample.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    mock_resp = {"message": {"content": "Adds two numbers"}}
    with patch.object(bridge, "ollama_request", return_value=mock_resp):
        res = bridge.handle_tool_call(
            "ollama_analizar_archivo",
            {"ruta": str(sample), "pregunta": "What does it do?"},
        )
    assert res["content"][0]["text"] == "Adds two numbers"


def test_handle_unknown_tool_returns_error():
    res = bridge.handle_tool_call("non_existent_tool", {})
    assert res["isError"] is True
