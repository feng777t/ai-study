import os
import json
from dotenv import load_dotenv
load_dotenv()

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Request(BaseModel):
    text: str


class ChatRequest(BaseModel):
    text: str
    question: str


class ExplainRequest(BaseModel):
    material: str
    question: str
    options: list[str]
    answer: str
    user_choice: str = ""


async def call_deepseek(system_prompt: str, user_text: str) -> str:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise HTTPException(500, "DEEPSEEK_API_KEY 未设置，请检查 .env 文件")

    payload = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text}
        ]
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    try:
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                "https://api.deepseek.com/v1/chat/completions",
                headers=headers, json=payload
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
    except httpx.HTTPStatusError as e:
        raise HTTPException(502, f"DeepSeek API 返回错误 ({e.response.status_code}): {e.response.text[:300]}")
    except httpx.RequestError as e:
        raise HTTPException(502, f"无法连接 DeepSeek API: {str(e)}")
    except (KeyError, IndexError) as e:
        raise HTTPException(502, f"DeepSeek 响应格式异常: {str(e)}")


@app.post("/summarize")
async def summarize(req: Request):
    result = await call_deepseek(
        "你是一个学习助手，请用简洁的语言总结以下内容的核心要点，分点列出。不要使用markdown格式，直接输出纯文本。",
        req.text
    )
    return {"result": result}


@app.post("/questions")
async def questions(req: Request):
    raw = await call_deepseek(
        "你是一个老师，请根据用户提供的学习内容出3道选择题（每题4个选项）。"
        "严格按照以下JSON数组格式输出，不要输出任何其他内容：\n"
        '[{"question":"题目","options":["A. 选项A","B. 选项B","C. 选项C","D. 选项D"],"answer":"A"}]\n'
        "答案必须是单个大写字母 A/B/C/D。",
        req.text
    )

    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, list) or len(parsed) == 0:
            raise ValueError("不是有效的题目数组")
        for q in parsed:
            if not all(k in q for k in ("question", "options", "answer")):
                raise ValueError("题目字段不完整")
        return {"questions": parsed}
    except (json.JSONDecodeError, ValueError) as e:
        # 如果 AI 没返回合法 JSON，尝试从文本中提取
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            cleaned = "\n".join(lines[1:]) if len(lines) > 1 else cleaned
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            try:
                parsed = json.loads(cleaned)
                return {"questions": parsed}
            except (json.JSONDecodeError, ValueError):
                pass
        raise HTTPException(502, f"题目解析失败，AI 返回格式异常: {raw[:300]}")


@app.post("/explain")
async def explain(req: ExplainRequest):
    options_text = "\n".join(req.options)
    choice_info = f"\n学生选择了：{req.user_choice}" if req.user_choice else ""

    result = await call_deepseek(
        "你是一位老师，请对以下题目进行详细解析。"
        "包括：1. 正确答案是什么。2. 逐一分析每个选项为什么对或错。3. 涉及的知识点总结。"
        "不要使用markdown格式，直接输出纯文本。",
        f"学习材料：{req.material}\n\n"
        f"题目：{req.question}\n"
        f"选项：\n{options_text}\n"
        f"正确答案：{req.answer}{choice_info}"
    )
    return {"result": result}


@app.post("/chat")
async def chat(req: ChatRequest):
    result = await call_deepseek(
        "你是一个学习助手，根据用户提供的学习材料上下文来回答用户的问题。不要使用markdown格式，直接输出纯文本。",
        f"学习材料内容：\n{req.text}\n\n用户问题：{req.question}"
    )
    return {"result": result}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=3000)
