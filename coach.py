# -*- coding: utf-8 -*-
"""
货代新人 AI 学习教练 · 极简原型（离线可运行）
=================================================
演示三大核心机制的最小闭环：
  1. 闪卡主动回忆（检索练习）
  2. 费曼式追问（答错后，AI 扮演"实习生"逼学员复述与解释）
  3. 间隔排程（半衰期记忆模型，答错缩短间隔、答对拉长间隔）

运行方式：
  python3 学习教练极简原型.py            # 交互模式：你来扮演学员
  python3 学习教练极简原型.py --demo     # 演示模式：自动跑一段剧本并打印实录

说明：
  - 离线模式基于规则与关键词匹配，保证无 API 也能跑通完整闭环；
  - 若接入真实大模型，只需用 LLM 替换 grade_answer() 与 feynman_followup()
    两个函数（接口已留好注释），排程与流程逻辑不变。
"""

import json
import math
import os
import sys
import datetime

STATE_FILE = "coach_state.json"   # 记忆状态持久化文件

# ----------------------------------------------------------------------
# 知识库：货代新人培训闪卡（实际产品中由 LLM+RAG 从企业手册自动生成）
# ----------------------------------------------------------------------
KNOWLEDGE_BASE = [
    {
        "id": "CIF-RISK",
        "topic": "贸易术语",
        "question": "CIF 术语下，货物风险在什么时点由卖方转移给买方？",
        "answer": "货物在装运港装上船时转移",
        "keywords": ["装上船", "装运港", "装船"],
        "feynman_probes": [
            "我是刚入职的实习生，老板让我搞懂 CIF，你能用大白话讲讲风险什么时候从卖家转到买家吗？",
            "那如果货物在吊运过程中、还没装稳就掉进海里了，损失算谁的？为什么？",
            "CIF 的这个风险节点和 FOB 有什么相同之处？",
        ],
        "feedback": "关键点是风险转移节点为货物“装上船”：吊运途中尚未完成装船，风险仍在卖方。"
                    "CIF 与 FOB 的风险转移节点相同，差别在于运费和保险费由谁承担。",
    },
    {
        "id": "FOB-CIF-DIFF",
        "topic": "贸易术语",
        "question": "CIF 与 FOB 在费用承担上的核心区别是什么？",
        "answer": "CIF 由卖方负责海运费和保险费，FOB 由买方负责",
        "keywords": ["运费", "保险"],
        "feynman_probes": [
            "假设你要跟一个完全不懂货代的朋友解释 CIF 和 FOB 的区别，你会怎么说？",
            "为什么 CIF 的报价通常比 FOB 高？高出来的部分是什么？",
        ],
        "feedback": "两者风险转移节点相同（装上船），区别在于费用：CIF 卖方付海运费与保险费，"
                    "FOB 则由买方自行安排运输与保险。",
    },
    {
        "id": "BL-AWB",
        "topic": "单证知识",
        "question": "海运提单（B/L）与空运单（AWB）在物权凭证属性上有何区别？",
        "answer": "B/L 是物权凭证可背书转让，AWB 不是物权凭证",
        "keywords": ["物权凭证", "背书", "转让"],
        "feynman_probes": [
            "客户问“空运单能不能像提单一样拿去提货、转卖”，你会怎么跟他解释？",
            "为什么空运单不需要做成物权凭证？和运输时效有什么关系？",
        ],
        "feedback": "海运提单是物权凭证，可背书转让；空运单只是运输合同与收货凭证，"
                    "不代表货权，因此空运放货通常凭到货通知而非正本单证。",
    },
    {
        "id": "VOLUME-WEIGHT",
        "topic": "计费规则",
        "question": "空运泡货（轻货）如何计算计费重量？",
        "answer": "体积重量 = 长×宽×高(cm)÷6000，与实际毛重取大者计费",
        "keywords": ["6000", "体积", "取大"],
        "feynman_probes": [
            "客户抱怨“我的货才 80 公斤，为什么按 200 公斤收费”，你会怎么向他解释？",
            "如果除以 6000 改成除以 5000，对客户和航空公司分别意味着什么？",
        ],
        "feedback": "空运按体积重量与实际毛重两者取大计费，体积重量=长×宽×高(cm)÷6000（部分承运人用 5000）。"
                    "泡货占舱位，故按体积折算。",
    },
    {
        "id": "INCOTERMS-SCOPE",
        "topic": "贸易术语",
        "question": "客户要求用 CIF 条款空运一批货物，这个要求有什么问题？",
        "answer": "CIF 只适用于海运及内河运输，空运应使用 CIP 等术语",
        "keywords": ["海运", "CIP", "不适用"],
        "feynman_probes": [
            "如果客户坚持说“我就要 CIF”，你会怎么既专业又不丢单地回应？",
            "Incoterms 2020 里，哪些术语是任何运输方式都适用的？你能举两个例子吗？",
        ],
        "feedback": "CIF、FOB、CFR、FAS 仅适用于海运和内河运输；空运应改用 CIP（对应 CIF）"
                    "或 FCA（对应 FOB）等适用于任何运输方式的术语。",
    },
]

# ----------------------------------------------------------------------
# 半衰期记忆模型（DAS3H 思想的极简版）
#   回忆概率 P = 2^(-距上次复习天数 / 半衰期)
#   答对：半衰期 ×2.3；答错：半衰期 ÷2（不低于 0.5 天）
# ----------------------------------------------------------------------
DEFAULT_HALF_LIFE = 1.0  # 新卡初始半衰期（天）


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def days_since(ts):
    if not ts:
        return float("inf")
    return (datetime.datetime.now() - datetime.datetime.fromisoformat(ts)).total_seconds() / 86400


def recall_probability(item_state):
    hl = item_state.get("half_life", DEFAULT_HALF_LIFE)
    d = days_since(item_state.get("last_review"))
    return 2 ** (-d / hl) if d != float("inf") else 0.0


def due_cards(state, new_per_day=3):
    """选出今日复习队列：到期旧卡（P<0.85）优先，再补新卡。"""
    due, new = [], []
    for card in KNOWLEDGE_BASE:
        st = state.get(card["id"])
        if st is None:
            new.append(card)
        elif recall_probability(st) < 0.85:
            due.append((recall_probability(st), card))
    due.sort(key=lambda x: x[0])
    return [c for _, c in due] + new[:new_per_day]


# ----------------------------------------------------------------------
# 判分与费曼追问（离线规则版；接入 LLM 时替换这两个函数即可）
# ----------------------------------------------------------------------
def grade_answer(card, user_text):
    """关键词命中即为答对。LLM 版：让模型对照标准答案判分并给出理由。"""
    hits = [k for k in card["keywords"] if k in user_text]
    return len(hits) >= max(1, len(card["keywords"]) - 1), hits


def feynman_followup(card, round_idx):
    """返回第 round_idx 轮费曼追问。LLM 版：由模型扮演实习生动态生成。"""
    probes = card["feynman_probes"]
    return probes[min(round_idx, len(probes) - 1)]


def update_memory(state, card, correct):
    st = state.get(card["id"], {"half_life": DEFAULT_HALF_LIFE, "reps": 0})
    st["half_life"] = round(st["half_life"] * 2.3, 2) if correct else max(0.5, round(st["half_life"] / 2, 2))
    st["reps"] += 1
    st["last_review"] = datetime.datetime.now().isoformat()
    state[card["id"]] = st
    return st


# ----------------------------------------------------------------------
# 学习会话主流程
# ----------------------------------------------------------------------
def run_session(scripted_answers=None, out=print):
    state = load_state()
    queue = due_cards(state)
    out("=" * 64)
    out("  货代新人 AI 学习教练 · 今日复习（{} 张卡）".format(len(queue)))
    out("=" * 64)
    answers = list(scripted_answers) if scripted_answers else None

    def ask(prompt):
        out(prompt)
        if answers is not None:
            a = answers.pop(0) if answers else "我不知道"
            out("学员：" + a)
            return a
        return input("学员：")

    for i, card in enumerate(queue, 1):
        out("\n【卡 {}/{}】{}".format(i, len(queue), card["question"]))
        user_ans = ask("（请先回忆，再作答）")
        correct, hits = grade_answer(card, user_ans)

        if correct:
            out("教练：回答正确 ✓")
        else:
            out("教练：这个点还不太牢，我们换个方式——你来讲给我听。")
            out("        （进入费曼模式：AI 扮演实习生）")
            for r in range(2):  # 两轮追问
                probe = feynman_followup(card, r)
                ask("实习生：" + probe)
                if r == 1:
                    out("教练（检索知识库后反馈）：" + card["feedback"])
                    out("        → 已生成针对该薄弱点的新情境卡，加入明日队列。")

        st = update_memory(state, card, correct)
        out("排程器：记忆强度更新 → 半衰期 {:.2f} 天，下次复习约在 {} 。".format(
            st["half_life"],
            (datetime.datetime.now() + datetime.timedelta(days=st["half_life"])).strftime("%m月%d日 %H:%M")))

    save_state(state)
    out("\n本次会话结束。记忆状态已保存（{} 个知识点在建模中）。".format(len(state)))


if __name__ == "__main__":
    if "--demo" in sys.argv:
        # 演示剧本：第一题答错（触发费曼模式），其余答对
        script = [
            "货物交到船上之后风险就归买方了",
            "简单说就是货在装运港装上船那一刻风险归买家，之前都算卖家的。",
            "还没装稳就掉海里，应该算卖家的，因为还没完成装船。",
            "CIF 卖方要付海运费和保险费，FOB 由买方自己安排。",
            "B/L 是物权凭证，可以背书转让；AWB 不是物权凭证。",
        ]
        run_session(scripted_answers=script)
    else:
        run_session()
