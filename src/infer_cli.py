# -*- coding: utf-8 -*-
import os, argparse
from dotenv import load_dotenv
from openai import OpenAI
from model_config import FT_MODEL_ID

def main():
    parser = argparse.ArgumentParser(description="Inference with fine-tuned discourse model")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--text", help="Arabic text directly")
    g.add_argument("--file", help="Path to text file")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Please set OPENAI_API_KEY in env or .env file")

    client = OpenAI(api_key=api_key)

    if args.file:
        if not os.path.exists(args.file):
            raise FileNotFoundError(f"File not found: {args.file}")
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read().strip()
    else:
        text = args.text.strip()

    system_msg = (
        "أنت خبير في تحليل الخطاب العربي. "
        "أعد فقط JSON بالحقول: ideological_tags, syntactic_tags, functional_tags, discourse_tags."
    )

    resp = client.chat.completions.create(
        model=FT_MODEL_ID,
        messages=[
            {"role":"system","content": system_msg},
            {"role":"user","content": text}
        ],
        response_format={"type":"json_object"}
    )
    print(resp.choices[0].message.content)

if __name__ == "__main__":
    main()
