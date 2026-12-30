"""Regenerate native ComfyUI examples without a browser, GPU or the model."""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t8groova.params import LYRICS, PROMPT

EN = """[intro]

[verse]
A light in the laundromat
A loose key in my coat
The rain draws a map on the window
To the place we used to go

[chorus]
Leave a little room for the morning
Leave a little blue in the sky
When the last night bus turns the corner
I can see the other side

[verse]
The kettle starts to whistle
The newspaper arrives
All the quiet little details
Are coming back to life

[bridge]
I count three steps to the doorway
Four from the door to the street
Somewhere a train is calling
Out of time with my feet

[chorus]
Leave a little room for the morning
Leave a little blue in the sky
When the last night bus turns the corner
I can see the other side

[outro]
I can see the other side"""
EN_STYLE = "English soul ballad, tender low female voice, Rhodes piano, brushed drums, upright bass, a wide final chorus"
MODEL, SETTINGS = "T8_GROOVA_MODEL", "T8_GROOVA_OPTIONS"


def write(path, value):
    dst = ROOT / path
    dst.parent.mkdir(exist_ok=True, parents=True)
    dst.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def build(number, name, zh):
    nodes, links = [], []

    def add(kind, box, title, values, inputs=(), outputs=(), color=("#263a45", "#182734")):
        node = {"id": len(nodes)+1, "type": kind, "pos": box[:2], "size": box[2:],
                "flags": {}, "order": len(nodes), "mode": 0, "title": title[0 if zh else 1],
                "inputs": [{"name": n, "type": t, "link": None, **({"shape": 7} if n in ("options",) else {})}
                           for n, t in inputs],
                "outputs": [{"name": n, "type": t, "links": [], "slot_index": i}
                            for i, (n, t) in enumerate(outputs)],
                "properties": {"Node name for S&R": kind}, "widgets_values": values,
                "color": color[0], "bgcolor": color[1]}
        nodes.append(node)
        return node

    def link(source, slot, dest, pin):
        port = source["outputs"][slot]
        idx = len(links)+1
        links.append([idx, source["id"], slot, dest["id"], pin, port["type"]])
        port["links"].append(idx)
        dest["inputs"][pin]["link"] = idx

    def report(source, slot, box, title):
        link(source, slot, add("PreviewAny", box, title, [], [("source", "*")], [("STRING", "STRING")]), 0)

    green = ("#244840", "#162e29")
    amber = ("#5c442b", "#312619")
    violet = ("#473857", "#291f35")
    if number == 5:
        check = add("T8GroovaCheck", [40, 100, 360, 130], ("模型与环境检查", "Check local installation"),
                    ["auto", False], (), [("report", "STRING")], violet)
        report(check, 0, [480, 100, 620, 430], ("检查报告 · 缺件与版本", "Setup report · files and versions"))
    else:
        loader = add("T8GroovaLoader", [40, 100, 325, 152],
                     ("加载模型 · 仅限非商业学术研究", "Model · Academic research only"),
                     ["auto", "auto", "balanced"], (), [("model", MODEL)], violet)
        options = None
        if number in (2, 4):
            options = add("T8GroovaSampling", [40, 325, 325, 260],
                          ("采样设置 · 每块 40 步", "Sampling · 40 steps per patch"),
                          [40, 1.5, 3000, 0.8, 0.95, 10 if number == 4 else 0], (), [("options", SETTINGS)])
        for row in range(2 if number == 3 else 1):
            offset = row * 795
            cot = number == 2 or bool(row)
            song = add("T8GroovaGenerate", [435, 100+offset, 480, 655],
                       ("先写 ABC 乐谱再演唱", "Plan ABC, then sing") if cot else ("直接生成 · 分段歌词", "Direct · section lyrics"),
                       [EN_STYLE if number == 2 else PROMPT, EN if number == 2 else LYRICS,
                        42, "fixed", cot, [0, 35, 0, 45, 90][number]],
                       [("model", MODEL), ("options", SETTINGS)],
                       [("audio", "AUDIO"), ("abc", "STRING"), ("used_seed", "INT"),
                        ("duration", "FLOAT"), ("report", "STRING")])
            link(loader, 0, song, 0)
            if options:
                link(options, 0, song, 1)
            preview = add("PreviewAudio", [1040, 100+offset, 455, 140],
                          ("试听 · 48 kHz 双声道", "Listen · 48 kHz stereo"),
                          [], [("audio", "AUDIO")], [("audio", "AUDIO")], green)
            link(song, 0, preview, 0)
            save = add("SaveAudioAdvanced", [1040, 305+offset, 455, 180], ("导出 FLAC", "Save FLAC"),
                       [f"audio/Groova/{number:02d}-" + ("ABC" if cot else "Direct"), "flac"],
                       [("audio", "AUDIO")], [("audio", "AUDIO")], amber)
            link(song, 0, save, 0)
            if number == 4:
                unload = add("T8GroovaRelease", [1040, 865, 455, 90], ("完成后卸载本模型", "Release this model after synthesis"),
                             [], [("model", MODEL), ("audio", "AUDIO")], [("report", "STRING")], violet)
                link(loader, 0, unload, 0)
                link(song, 0, unload, 1)
            if cot:
                report(song, 1, [1040, 550+offset, 455, 190], ("本次 ABC 乐谱", "Generated ABC"))
            report(song, 4, [1040, (805 if cot else 550)+offset, 455, 195 if cot else 245],
                   ("报告 · 时长与结束原因", "Report · duration and stop reason"))
    lang = "zh" if zh else "en"
    filename = f"{number:02d}-{lang.upper()}-{name}"
    graph = dict(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"t8groova/{lang}/{number}")), revision=0,
                 last_node_id=len(nodes), last_link_id=len(links), nodes=nodes, links=links, groups=[],
                 config={}, extra={"ds": {"scale": {1: 0.85, 2: 0.74, 3: 0.51, 4: 0.78, 5: 0.95}[number], "offset": [70, 48]}}, version=0.4)
    if number == 4:
        # Native 0.4 reroutes keep the unload connections clear of the prompt editor.
        model_link, audio_link = (pin["link"] for pin in unload["inputs"])
        graph["extra"].update(
            linkExtensions=[{"id": model_link, "parentId": 3}, {"id": audio_link, "parentId": 4}],
            reroutes=[
                {"id": 1, "pos": [390, 230], "linkIds": [model_link]},
                {"id": 2, "pos": [390, 760], "parentId": 1, "linkIds": [model_link]},
                {"id": 3, "pos": [485, 875], "parentId": 2, "linkIds": [model_link]},
                {"id": 4, "pos": [962, 740], "linkIds": [audio_link]},
            ],
        )
    write(f"example_workflows/{filename}.json", graph)


if __name__ == "__main__":
    for i, names in enumerate([("中文短歌", "short-song"), ("英文整曲与自动写谱", "full-song-abc"),
                               ("同词同种子对照", "direct-vs-abc"), ("分块解码与显存释放", "chunked-release"),
                               ("环境与模型检查", "diagnostics")], 1):
        build(i, names[0], True)
        build(i, names[1], False)
    write("docs/api/minimal.json", {
        "1": dict(class_type="T8GroovaLoader", inputs=dict(directory="auto", device="auto", acceleration="balanced")),
        "2": dict(class_type="T8GroovaGenerate", inputs=dict(model=["1", 0], style_prompt=PROMPT, lyrics=LYRICS,
                                                         seed=42, cot=False, seconds=35)),
        "3": dict(class_type="PreviewAudio", inputs=dict(audio=["2", 0])),
        "4": dict(class_type="SaveAudioAdvanced", inputs=dict(audio=["2", 0], filename_prefix="audio/Groova", format="flac")),
        "5": dict(class_type="PreviewAny", inputs=dict(source=["2", 4])),
    })
