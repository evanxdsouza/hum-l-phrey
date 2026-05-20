# HuM(l)phrey

**A fine-tuned GPT-2 model that dispenses bureaucratic wisdom in the style of Sir Humphrey Appleby, KCB, MVO, MA (Oxon)**

---

## What is this

HuM(l)phrey is a small language model fine-tuned on 500 synthetic quotes in the register of Sir Humphrey Appleby — the career civil servant from *Yes Minister* and *Yes Prime Minister*, renowned for his elaborate subordinate clauses, strategic obfuscation, and the ability to say absolutely nothing across four hundred words with remarkable conviction.

The name is a pun. `(l)` denotes the loss function. This was considered very clever at the time.

---

## How it was built

- **Base model:** GPT-2 (117M parameters, OpenAI)
- **Fine-tuning framework:** HuggingFace Transformers + Trainer API
- **Dataset:** 500 synthetic Humphrey-style aphorisms across 22 categories including Bureaucratic Deflection, Institutional Wisdom, Crisis Management, and Democratic Theory
- **Training:** 10 epochs, learning rate 5e-5, batch size 4, on a T4 GPU
- **Final training loss:** 0.04 (aggressively overfit, which, in a model designed to sound like one specific person, is arguably a feature)

---

## Sample outputs

**Prompt:** *"The Minister's proposal to"*

> "The Minister's proposal to reform the trade body will take time. Time is what allows us to achieve our objectives and minimises the friction that ensures when we do not have the agreement ourselves. One should never waste a crisis. There are always options. Whether one succeeds in this is worth a moment of reflection. Nothing concentrates the departmental mind like discovering that the telephone—"

**Prompt:** *"The Minister's proposal to"* (second run)

> "Reform requires consensus, and consensus requires time, and time is what reforms run out of before the next election. The best time to reform an institution is before it is powerful enough to resist. Once it is powerful enough to resist, it is too powerful to reform."

---

## Honest assessment

HuM(l)phrey occasionally produces genuine insight. It occasionally produces a journalist called AMY GOODMAN. The ratio between these outcomes is approximately 2:1 in favour of insight, which compares favourably to most Select Committees.

Generation quality improves significantly with `repetition_penalty=1.3` and `temperature=0.85`. Without these, the model develops an unfortunate tendency to discuss the optimal tenure of a good official for several hundred tokens without resolution.

---

## Usage

```python
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

model = GPT2LMHeadModel.from_pretrained("./humphrey_model")
tokenizer = GPT2Tokenizer.from_pretrained("./humphrey_model")

inputs = tokenizer("The Minister's proposal to", return_tensors="pt")

outputs = model.generate(
    **inputs,
    max_new_tokens=120,
    temperature=0.85,
    top_p=0.90,
    repetition_penalty=1.3,
    do_sample=True,
    pad_token_id=tokenizer.eos_token_id
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

---

## Limitations

- Occasionally hallucinates NPR journalists into Cabinet Office briefings
- Loss of 0.04 suggests the model has memorised rather than generalised, except when it hasn't, which is when it is most interesting
- Not suitable for actual governance, diplomatic correspondence, or any situation where coherence is strictly required
- Entirely suitable for everything else

---

## Why

Because the alternative was training from scratch on 8GB of soldered ChromeOS RAM, which would have produced something considerably worse and taken considerably longer.

GPT-2 already existed. The Civil Service already existed. One works with existing institutions rather than replacing them, wherever possible.

---

*Built with HuggingFace Transformers, Google Colab, and an unreasonable affection for a BBC sitcom that ended in 1988.*
