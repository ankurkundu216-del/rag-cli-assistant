from datetime import datetime
import requests
from pathlib import Path
from Utilities.utilities import log
from rag import search
import ast
import operator
import json

NOTES_PATH = Path("agent_notes.txt")

def save_note(note):
    cleaned = (note or "").strip()
    if not cleaned:
        return "Cannot save an empty note."
    with NOTES_PATH.open("a", encoding="utf-8") as f:
        f.write(cleaned + "\n")
    return "Note saved."

def get_user_city():
    return "Bangalore"

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.floordiv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}

def _eval_math(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_math(node.left), _eval_math(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_math(node.operand))
    raise ValueError("Unsupported expression")

def calculate(expression):
    try:
        tree = ast.parse(expression, mode="eval")
        return str(_eval_math(tree.body))
    except Exception as exc:
        return f"Math error: {exc}"

def get_wikipedia_summary(topic):
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(topic)}"
    resp = requests.get(url, headers={"User-Agent": "agent-demo/1.0"}, timeout=10)
    if resp.status_code != 200:
        return f"No summary found for '{topic}' (HTTP {resp.status_code})."
    data = resp.json()
    return data.get("extract") or "No summary text available."

def get_country_info(country):
    url = f"https://restcountries.com/v3.1/name/{requests.utils.quote(country)}"
    resp = requests.get(url, timeout=10)
    if resp.status_code != 200:
        return f"Country '{country}' not found (HTTP {resp.status_code})."

    data = resp.json()
    if not isinstance(data, list) or not data:
        return f"Unexpected response for '{country}': {data}"

    c = data[0]
    capital = ", ".join(c.get("capital", [])) or "N/A"
    region = c.get("region", "N/A")
    pop = c.get("population", "N/A")
    return f"{c['name']['common']}: capital={capital}, region={region}, population={pop}"


def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_city_weather(city):
    url = f"https://wttr.in/{city}?format=3"
    response = requests.get(url, timeout=10)
    response.raise_for_status() # This will raise HTTPError is something went wrong
    return response.text

def read_notes():
    if not NOTES_PATH.exists():
        return "No notes yet."
    content = NOTES_PATH.read_text(encoding="utf-8").strip()
    return content or "No notes yet."

def search_knowledge_base(query, top_k=2):
    results = search(query, top_k=top_k)
    log(f" Knowledge Base Search: {query}")
    for r in results:
        log(f"  {r['score']:.2f} - {r['source']}    #{r['chunk_id']}")
    blocks = []
    for r in results:
        sourcefilename = r['source']
        chunkId = r['chunk_id']
        chunkText = r['text']

        header = f"[{sourcefilename}    #{chunkId}]"
        block = f"{header}\n{chunkText}"
        blocks.append(block)
    return "\n\n".join(blocks)

TOOLS = [
    {
        "type" : "function",
        "function" : {
            "name" : "get_current_time",
            "description" : "Returns the current date and time as a formatted string.",
            "parameters" : {
                "type" : "object",
                "properties" : {}
            }
        }
    },
    {
        "type" : "function",
        "function" : {
            "name" : "get_city_weather",
            "description" : "Returns the current weather for a given city.",
            "parameters" : {
                "type" : "object",
                "properties" : {
                    "city" : {
                        "type" : "string",
                        "description" : "City to get the weather for."
                    }
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluates a basic arithmetic expression safely.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression, e.g. (120 * 0.18) + 50"
                    }
                },
                "required": ["expression"]
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_wikipedia_summary",
            "description": "Fetches a short Wikipedia summary for a topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Article title or topic",
                    }
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_country_info",
            "description": "Returns capital, region, and population for a country.",
            "parameters": {
                "type": "object",
                "properties": {
                    "country": {
                        "type": "string",
                        "description": "Country name",
                    }
                },
                "required": ["country"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Appends a short note to local storage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {
                        "type": "string",
                        "description": "Note text to save",
                    }
                },
                "required": ["note"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_notes",
            "description": "Reads all saved local notes.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_user_city",
            "description": "Returns the city where the user lives. Use this when the user says 'my city', 'where I live', or 'my location' without naming the city.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Search internal policy, HR, leave, medical, travel expense, "
                "hiring, RCA, and technical documents for factual answers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query or question to look up.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of top chunks to return (default: 3).",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        },
    },

]


FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time" : get_current_time,
    "get_city_weather" : get_city_weather,
    "calculate": calculate,
    "get_wikipedia_summary": get_wikipedia_summary,
    "get_country_info": get_country_info,
    "save_note": save_note,
    "read_notes": read_notes,
    "get_user_city": get_user_city,
    "search_knowledge_base": search_knowledge_base
}

def run_tool(tool_call):
    func_name = tool_call.function.name
    func_args = {}
    
    try:
        func_args = json.loads(tool_call.function.arguments or "{}")
        log(f"🔧 {func_name}({func_args})")
        fn = FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
        result = fn(**func_args)
    except Exception as e:
        result = f"Error while running  {func_name} : {e}"
    
    log(f"   ↳ {result}")
    return str(result)