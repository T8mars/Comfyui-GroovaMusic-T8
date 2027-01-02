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
    dst.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf8"))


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
        output = add("PreviewAny", box, title, [], [("source", "*")], [("STRING", "STRING")])
        link(source, slot, output, 0)
        return output

    green = ("#244840", "#162e29")
    amber = ("#5c442b", "#312619")
    violet = ("#473857", "#291f35")
    # Native LiteGraph reroutes stay in the workflow. No browser extension.
    reroutes, extensions = [], []

    def route(dest, pin, *points):
        lid = dest["inputs"][pin]["link"]
        parent = None
        for x, y in points:
            entry = {"id": len(reroutes) + 1, "pos": [x, y], "linkIds": [lid]}
            if parent is not None:
                entry["parentId"] = parent
            reroutes.append(entry)
            parent = entry["id"]
        extensions.append({"id": lid, "parentId": parent})

    def widget_link(source, slot, dest, name):
        # Retain the widget values as sensible defaults if the user disconnects it.
        pin = len(dest["inputs"])
        labels = {"style_prompt": ("曲风", "Style"), "lyrics": ("歌词", "Lyrics"), "seed": ("A 的种子", "Seed from A")}
        dest["inputs"].append({"name": name, "label": labels[name][0 if zh else 1], "type": source["outputs"][slot]["type"],
                               "widget": {"name": name}, "link": None})
        link(source, slot, dest, pin)

    def song(x, y, w, h, title, cot, seconds):
        node = add("T8GroovaGenerate", [x, y, w, h], title,
                   [EN_STYLE if number == 2 else PROMPT, EN if number == 2 else LYRICS, 42, "fixed", cot, seconds],
                   [("model", MODEL), ("options", SETTINGS)],
                   [("audio", "AUDIO"), ("abc", "STRING"), ("used_seed", "INT"),
                    ("duration", "FLOAT"), ("report", "STRING")])
        link(loader, 0, node, 0)
        return node

    def listen(source, box, title):
        player = add("PreviewAudio", box, title, [], [("audio", "AUDIO")], [("audio", "AUDIO")], green)
        link(source, 0, player, 0)
        return player

    def save(source, box, cot):
        export = add("SaveAudioAdvanced", box, ("导出 FLAC", "Save FLAC"),
                     [f"audio/Groova/{number:02d}-" + ("ABC" if cot else "Direct"), "flac"],
                     [("audio", "AUDIO")], [("audio", "AUDIO")], amber)
        link(source, 0, export, 0)

    if number == 5:
        check = add("T8GroovaCheck", [40, 100, 335, 130], ("模型与环境检查", "Check local installation"),
                    ["auto", False], (), [("report", "STRING")], violet)
        report(check, 0, [450, 100, 595, 490], ("检查报告 · 缺件与版本", "Setup report · files and versions"))
    else:
        loader = add("T8GroovaLoader", [40, 100, 295 if number == 3 else 315, 140],
                     ("加载模型 · 仅限非商业学术研究", "Model · Academic research only"),
                     ["auto", "auto", "balanced"], (), [("model", MODEL)], violet)
    if number == 3:
        # A and B must share actual inputs. Two copies of the same text or seed drift after editing.
        style = add("PrimitiveStringMultiline", [40, 315, 295, 142],
                    ("共用曲风与人声", "Shared style and voice"), [PROMPT], (), [("STRING", "STRING")], violet)
        words = add("PrimitiveStringMultiline", [40, 530, 295, 260],
                    ("共用分段歌词", "Shared lyrics"), [LYRICS], (), [("STRING", "STRING")], violet)
        first = song(422, 100, 273, 318, ("A · 直接生成，在此改种子", "A · Direct, set seed here"), False, 45)
        second = song(422, 530, 273, 318, ("B · 自动写谱，沿用 A 种子", "B · Plan ABC, use seed from A"), True, 45)
        for take, y, key in [(first, 100, "A"), (second, 530, "B")]:
            widget_link(style, 0, take, "style_prompt")
            widget_link(words, 0, take, "lyrics")
            player = listen(take, [765, y, 272, 140], (key + " · 试听", key + " · Listen"))
            save(player, [1095, y, 297, 163], take is second)
        widget_link(first, 2, second, "seed")
        route(second, 4, (730, 370), (672, 446), (417, 446), (383, 522))
        report(first, 4, [765, 320, 272, 150], ("A · 生成报告", "A · Report"))
        report(second, 1, [765, 760, 272, 153], ("B · ABC 乐谱", "B · ABC score"))
        detail = report(second, 4, [1095, 760, 297, 153], ("B · 生成报告", "B · Report"))
        route(detail, 0, (734, 673), (799, 710), (1038, 710), (1065, 751))
    elif number != 5:
        planned = number == 2
        title = (("先写 ABC 乐谱再演唱", "Plan ABC, then sing") if planned else
                 ("直接生成 · 上方曲风，下方歌词", "Direct · style above, lyrics below"))
        take = song(425, 100, 395, 590 if number == 4 else 650, title, planned, {1: 35, 2: 0, 4: 90}[number])
        if number in (2, 4):
            options = add("T8GroovaSampling", [40, 315, 315, 228],
                          ("采样设置 · 每块 40 步", "Sampling · 40 steps per patch"),
                          [40, 1.5, 3000, 0.8, 0.95, 10 if number == 4 else 0], (), [("options", SETTINGS)])
            link(options, 0, take, 1)
        listen(take, [892, 100, 342, 138], ("试听 · 48 kHz 双声道", "Listen · 48 kHz stereo"))
        save(take, [892, 300, 342, 168], planned)
        summary = ("报告 · 时长与结束原因", "Report · duration and stop reason")
        if planned:
            report(take, 1, [892, 528, 342, 143], ("本次 ABC 乐谱", "Generated ABC"))
            report(take, 4, [892, 730, 342, 150], summary)
        else:
            report(take, 4, [892, 528, 342, 176 if number == 4 else 228], summary)
        if number == 4:
            unload = add("T8GroovaRelease", [425, 772, 395, 85],
                         ("生成后卸载本模型", "Release this model after synthesis"),
                         [], [("model", MODEL), ("audio", "AUDIO")], [("report", "STRING")], violet)
            link(loader, 0, unload, 0)
            link(take, 0, unload, 1)
            route(unload, 0, (380, 227), (380, 727))
            route(unload, 1, (855, 672), (797, 719), (414, 719), (390, 768))
            report(unload, 0, [892, 772, 342, 123], ("卸载结果", "Release status"))
    lang = "zh" if zh else "en"
    filename = f"{number:02d}-{lang.upper()}-{name}"
    view = {"scale": {1: 0.78, 2: 0.73, 3: 0.69, 4: 0.73, 5: 0.89}[number], "offset": [66, 74]}
    graph = dict(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"t8groova/{lang}/{number}")), revision=1,
                 last_node_id=len(nodes), last_link_id=len(links), nodes=nodes, links=links, groups=[],
                 config={}, extra={"ds": view}, version=0.4)
    if reroutes:
        graph["extra"].update(linkExtensions=extensions, reroutes=reroutes)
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
