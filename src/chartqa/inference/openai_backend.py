import base64
import mimetypes
from pathlib import Path


class Backend:
    def __init__(self, base, decode):
        from openai import OpenAI
        self.client = OpenAI(base_url=decode["base_url"], api_key="local")
        self.decode = decode

    def generate(self, rows, adapter):
        results = []
        for row in rows:
            path = Path(row["images"][0])
            url = "data:" + mimetypes.guess_type(path)[0] + ";base64," + base64.b64encode(path.read_bytes()).decode()
            content = [{"type": "image_url", "image_url": {"url": url}},
                       {"type": "text", "text": row["messages"][0]["content"].removeprefix("<image>")}]
            response = self.client.chat.completions.create(model=self.decode["served_models"][str(adapter)],
                        messages=[{"role": "user", "content": content}], **self.decode["sampling"])
            choice = response.choices[0]
            results.append(dict(completion=choice.message.content, finish_reason=choice.finish_reason,
                                tokens=dict(prompt=response.usage.prompt_tokens, completion=response.usage.completion_tokens)))
        return results
