"""生成一份“带噪声”的假识别结果（asr_words.json），用于验证 realign 与对齐/渲染环节。

故意注入的噪声：
  * 间奏处幻听复读（多余识别词）
  * 近音错字（星光 → 心光）
  * 低置信识别词
  * 尾字拖长音
  * 最后一行整行漏识别
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lyrics_sync.lyrics import parse_lyrics, read_text  # noqa: E402

HERE = Path(__file__).resolve().parent


def main() -> None:
    lines = parse_lyrics(read_text(HERE / "demo_lyrics.txt"))
    words = []
    t = 12.30
    dur = 0.32

    for li, ln in enumerate(lines):
        if li == len(lines) - 1:
            break  # 最后一行故意不识别 → 模拟整行漏识别
        for u in ln["units"]:
            w = {"text": u["display"], "start": round(t, 3), "end": round(t + dur, 3), "prob": 0.9}
            if u["display"] == "星":
                w["text"] = "心"      # 近音错字
                w["prob"] = 0.55
            if u["display"] == "灯":
                w["prob"] = 0.40      # 低置信
            words.append(w)
            t += dur
        t += 0.9
        if li == 3:  # 主歌结束后进间奏：幻听复读
            for k in range(3):
                words.append(
                    {
                        "text": "啦啦",
                        "start": round(t + k * 0.4, 3),
                        "end": round(t + k * 0.4 + 0.35, 3),
                        "prob": 0.35,
                    }
                )
            t += 3.0

    for w in words:  # 尾字拖长音
        if w["text"] == "唱":
            w["end"] = round(w["end"] + 0.9, 3)

    payload = {
        "meta": {
            "engine": "synthetic",
            "model": "fake",
            "language": "zh",
            "audio_duration": round(t + 4.0, 2),
            "note": "人工构造的假识别结果，仅用于验证对齐与渲染",
        },
        "words": words,
    }
    out = HERE / "fake_asr_words.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out} ({len(words)} words)")


if __name__ == "__main__":
    main()
