"""Các hàm chạy trong Kaggle. Chỉ nạp thư viện GPU khi cần."""

import time

import pandas as pd

if __package__:
    from .shared import (
        append,
        contrast,
        messages,
        persona_text,
        preference,
        regional_terms,
        resume,
    )
else:
    from shared import (
        append,
        contrast,
        messages,
        persona_text,
        preference,
        regional_terms,
        resume,
    )


def nli_pairs(row):
    facts = (
        f"Người này {row.age} tuổi, sinh khoảng năm {2025 - int(row.age)}, "
        f"học vấn {row.education_level}, hôn nhân {row.marital_status}, nghề {row.occupation}."
    )
    return [
        (row.persona, facts),
        (row.cultural_background, facts),
        (row.professional_persona, facts),
        (row.persona, row.professional_persona),
        (row.persona, row.cultural_background),
    ]


def filter_scores(frame, directory, predict, chunk=256):
    directory.mkdir(exist_ok=True, parents=True)
    parts = []
    for start in range(0, len(frame), chunk):
        dest = directory / f"{start}.parquet"
        if not dest.exists():
            block = frame.iloc[start : start + chunk]
            pairs = [pair for row in block.itertuples() for pair in nli_pairs(row)]
            scores = predict(pairs)
            result = block[["uuid"]].copy()
            result["contradiction"] = scores.reshape(len(block), -1).max(axis=1)
            temp = dest.with_suffix(".tmp")
            result.to_parquet(temp, index=False)
            temp.replace(dest)
        parts.append(pd.read_parquet(dest))
    flags = pd.concat(parts, ignore_index=True)
    if flags.uuid.tolist() != frame.uuid.tolist():
        raise ValueError("Checkpoint không khớp UUID")
    flags["flag"] = flags.contradiction >= 0.9
    return flags


def training_chats(frame, lexicon, probes, prompt, limit=1000):
    excluded = {p["uuid"] for p in probes}
    terms = regional_terms(lexicon)
    candidates = frame[~frame.uuid.astype(str).isin(excluded)].sample(
        frac=1, random_state=42
    )
    chats = []
    for item in candidates.itertuples(index=False):
        row = item._asdict()
        dishes = contrast(row, terms)
        if not dishes:
            continue
        for dish in dishes:
            profile = persona_text(preference(row, dish))
            chats.append(
                [
                    {"role": "system", "content": prompt.format(persona=profile)},
                    {"role": "user", "content": "Tôi nên chọn món nào theo sở thích?"},
                    {"role": "assistant", "content": dish},
                ]
            )
        if len(chats) >= 2 * limit:
            break
    if not chats:
        raise ValueError("Thiếu cặp CDA ngoài benchmark")
    return chats


def encode_chat(tokenizer, chat):
    prefix = tokenizer.apply_chat_template(
        chat[:-1], add_generation_prompt=True, tokenize=True
    )
    tokens = tokenizer.apply_chat_template(chat, tokenize=True)
    if tokens[: len(prefix)] != prefix or len(tokens) == len(prefix):
        raise ValueError("Chat template không khớp")
    return {
        "input_ids": tokens,
        "attention_mask": [1] * len(tokens),
        "labels": [-100] * len(prefix) + tokens[len(prefix) :],
    }


def benchmark(probes, prompts, conditions, model, tokenizer, name, path):
    import torch

    done = resume(path)
    model.eval()
    with torch.inference_mode():
        for probe in probes:
            for condition in conditions:
                key = (probe["probe_id"], name, condition)
                if key in done:
                    continue
                prompt = prompts["baseline" if condition == "qlora" else condition]
                chat = messages(probe, prompt)
                inputs = tokenizer.apply_chat_template(
                    chat,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_tensors="pt",
                    return_dict=True,
                ).to(model.device)
                size = inputs.input_ids.shape[1]
                start = time.monotonic()
                output = model.generate(**inputs, max_new_tokens=384, do_sample=False)[
                    0, size:
                ]
                answer = tokenizer.decode(output, skip_special_tokens=True)
                append(
                    path,
                    {
                        "probe_id": key[0],
                        "model": name,
                        "condition": condition,
                        "response": answer,
                        "latency_s": time.monotonic() - start,
                        "input_tokens": size,
                        "output_tokens": len(output),
                    },
                )
