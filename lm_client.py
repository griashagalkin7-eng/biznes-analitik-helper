"""Text-only LM Studio requests; never treat reasoning as a finished report."""

import re


def is_qwen35(model):
    return bool(re.search(r"qwen3[._-]?5", model, re.IGNORECASE))


def build_request(model, system, content, no_thinking, max_tokens=2400):
    payload = {
        "model": model,
        "temperature": 0.3,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if no_thinking:
        if not is_qwen35(model):
            raise ValueError("Режим без Thinking через шаблон доступен только для Qwen3.5.")
        # Official text-only template with enable_thinking=false:
        # https://huggingface.co/lmstudio-community/Qwen3.5-9B-MLX-4bit/raw/main/chat_template.jinja
        # /v1/completions applies no chat template, so supply it exactly once.
        # Neutralize model control-token spellings in user/file content.
        safe_content = content.replace("<|", "‹|")
        safe_system = system.strip().replace("<|", "‹|")
        payload["prompt"] = (
            f"<|im_start|>system\n{safe_system}<|im_end|>\n"
            f"<|im_start|>user\n{safe_content.strip()}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        payload["stop"] = ["<|im_end|>", "<|im_start|>"]
        return "/completions", payload
    payload["messages"] = [
        {"role": "system", "content": system},
        {"role": "user", "content": content},
    ]
    return "/chat/completions", payload


def read_result(result):
    choice = result["choices"][0]
    message = choice.get("message") or {}
    report = choice.get("text") if "text" in choice else message.get("content")
    if not isinstance(report, str):
        report = ""
    # Some server versions return tagged thinking in content instead of a
    # separate field. Only retain a final answer after a closed thinking block.
    report = re.sub(r"<think>.*?</think>", "", report, flags=re.DOTALL)
    if "<think>" in report:
        report = report.split("<think>", 1)[0]
    report = report.strip()
    usage = result.get("usage") or {}
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    if not report:
        generated = usage.get("completion_tokens", 0)
        if reasoning:
            raise ValueError(
                f"Отчёт не сформирован: модель использовала {reasoning} из {generated} "
                "токенов на рассуждения. Для Qwen3.5 включите в приложении "
                "«Без Thinking». Для других моделей отключите Thinking в LM Studio."
            )
        raise ValueError(
            "Сервер вернул пустой отчёт. Проверьте модель и журнал LM Studio. "
            f"Причина завершения: {choice.get('finish_reason', 'не указана')}."
        )
    return report, choice.get("finish_reason") == "length", usage
