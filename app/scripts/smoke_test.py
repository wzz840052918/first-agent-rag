"""冒烟测试
用法：
    python scripts/smoke_test.py --offline # 离线模式，只查.env是否有配置
    python scripts/smoke_test.py # 在线模式，查询LLM和Embedding是否可用
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import settings

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="只检查配置，不发送请求")
    args = parser.parse_args()

    missing = settings.missing()
    if missing:
        print(f"\n还缺配置：{', '.join(missing)}（去 .env 里填，Key 不要发给任何人）")
        return 1
    print("\n配置齐全")
    if args.offline:
        return 0

    from app.core.models import get_embeddings,get_llm
    reply = get_llm().invoke("正在进行开发连接测试，请只回复两个字：OK")
    print(f"LLM回复内容：[{reply.content}]")

    vector = get_embeddings().embed_query("冒烟测试")
    print(f"Embedding维度: [{len(vector)}](期望值：{settings.embedding_dim})")
    if len(vector) != settings.embedding_dim:
        print("维度错误，请检查配置或检查嵌入模型名称！")
        return 1

    print("\n冒烟测试通过： LLM和Embedding均能调通，维度一致.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())